package cli

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"unicode"

	"golang.org/x/term"
	"transcripts/internal/media"
	"transcripts/internal/output"
	"transcripts/internal/storage"
)

type choice struct{ label, id, action string }

// Keep cursor movement inside the rendered window and restore the terminal
// before running any external tools, model calls or line-based prompts.
func picker(matches func(string) []choice) (choice, error) {
	fd := int(os.Stdin.Fd())
	state, err := term.MakeRaw(fd)
	if err != nil {
		return choice{}, err
	}
	defer term.Restore(fd, state)
	defer fmt.Print("\r\033[J")
	r := bufio.NewReader(os.Stdin)
	width, height, err := term.GetSize(fd)
	if err != nil || width < 10 || height < 3 {
		width, height = 80, 24
	}
	page := max(1, min(12, height-2))
	var input []rune
	pos := 0
	list := matches("")
	for {
		var view strings.Builder
		view.WriteString("\r\033[J")
		line := func(s string) {
			chars := []rune(strings.Map(func(r rune) rune {
				if unicode.IsControl(r) {
					return ' '
				}
				return r
			}, s))
			if len(chars) > width-2 {
				chars = chars[:width-2]
			}
			view.WriteString(string(chars))
		}
		line("Paste a URL or search saved transcripts: " + string(input))
		start := max(0, pos-page+1)
		for i := start; i < min(len(list), start+page); i++ {
			view.WriteString("\r\n")
			prefix := "  "
			if i == pos {
				prefix = "› "
			}
			line(prefix + list[i].label)
		}
		fmt.Fprintf(&view, "\033[%dA\r", min(page, len(list)))
		fmt.Print(view.String())
		ch, _, err := r.ReadRune()
		if err != nil {
			return choice{}, err
		}
		switch ch {
		case 3, 4:
			return choice{}, io.EOF
		case '\r', '\n':
			return list[pos], nil
		case 27:
			next, err := r.ReadByte()
			if err != nil {
				return choice{}, err
			}
			if next == '[' {
				key, err := r.ReadByte()
				if err != nil {
					return choice{}, err
				}
				switch key {
				case 'A':
					pos = (pos + len(list) - 1) % len(list)
				case 'B':
					pos = (pos + 1) % len(list)
				}
			}
			continue
		case 127, 8:
			if len(input) > 0 {
				input = input[:len(input)-1]
			}
		case 21:
			input = nil
		default:
			if !unicode.IsControl(ch) {
				input = append(input, ch)
			}
		}
		pos = 0
		list = matches(strings.TrimSpace(string(input)))
	}
}

func (a *app) pick() (*storage.Session, error) {
	rows, err := a.db.List()
	if err != nil {
		return nil, err
	}
	saved := map[string]choice{}
	all := []choice{{label: "Start new session", action: "new"}}
	for _, s := range rows {
		title := s.Title
		if title == "" {
			title = s.ID
		}
		c := choice{fmt.Sprintf("%s (%s) [%s]", title, s.Type, s.CreatedAt[:min(10, len(s.CreatedAt))]), s.ID, "saved"}
		saved[s.ID] = c
		all = append(all, c)
	}
	c, err := picker(func(text string) []choice {
		if text == "" {
			return all
		}
		if _, ok := media.ParseContentInput(text); ok {
			return []choice{{"Process URL: " + text, text, "url"}}
		}
		var list []choice
		for _, id := range a.engine.Local(rows, text) {
			list = append(list, saved[id])
		}
		return append(list, choice{"Search by meaning: " + text, text, "find"})
	})
	if err != nil {
		return nil, err
	}
	switch c.action {
	case "saved":
		return a.db.Get(c.id)
	case "find":
		return a.engine.Find(a.ctx, c.id)
	case "new":
		fmt.Print("Video URL: ")
		c.id, err = bufio.NewReader(os.Stdin).ReadString('\n')
		if err != nil {
			return nil, err
		}
	}
	return a.process(strings.TrimSpace(c.id), false)
}

func (a *app) menu(s *storage.Session) error {
	r := bufio.NewReader(os.Stdin)
	var readErr error
	ask := func(prompt string) string {
		fmt.Print(prompt)
		var text string
		text, readErr = r.ReadString('\n')
		if readErr != nil {
			return ""
		}
		return strings.TrimSpace(text)
	}
	for readErr == nil && a.ctx.Err() == nil {
		action := strings.ToLower(ask("\n[n] New question  [a] Audit a topic  [p] Previous questions\n[o] Open summary  [r] Re-run  [e] Export  [d] Delete  [x] Exit\n> "))
		var err error
		switch action {
		case "x":
			return nil
		case "n", "a":
			prompt := "Question: "
			if action == "a" {
				prompt = "Topic to audit: "
			}
			if q := ask(prompt); q != "" {
				err = a.question(s, q, action == "a")
			}
		case "p", "e", "o":
			var rows []storage.QA
			rows, err = a.db.ListQA(s.ID)
			if err != nil {
				break
			}
			if action == "p" {
				if len(rows) == 0 {
					fmt.Println("No previous questions.")
					continue
				}
				for i := range rows {
					fmt.Printf("%d. %s\n", i+1, rows[len(rows)-1-i].Question)
				}
				if n, _ := strconv.Atoi(ask("Question number: ")); n >= 1 && n <= len(rows) {
					fmt.Println(rows[len(rows)-n].Answer)
				}
				continue
			}
			kind := "open"
			if action == "e" {
				kind = strings.ToLower(ask("Summary (html), transcript (txt), Q&A (md/json): "))
			}
			var path string
			path, err = output.Export(s, kind, rows)
			if err == nil {
				fmt.Println("Saved:", path)
			}
		case "r", "d":
			prompt := "Re-run and replace the transcript, summary and Q&A? [y/N] "
			if action == "d" {
				prompt = "Delete this session and all Q&A? [y/N] "
			}
			if v := strings.ToLower(ask(prompt)); v != "y" && v != "yes" {
				continue
			}
			if action == "d" {
				return a.delete(s.ID)
			}
			var fresh *storage.Session
			fresh, err = a.process(s.URL, true)
			if err == nil {
				s = fresh
				display(s, true)
			}
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "Error:", err)
		}
	}
	if errors.Is(readErr, io.EOF) {
		return nil
	}
	return readErr
}
