package media

import (
	"net/url"
	"regexp"
	"strings"
)

// Content identifies a provider resource and the stable key used in storage.
type Content struct {
	ContentType  string
	SourceID     string
	ContentID    string
	CanonicalURL string
}

var (
	youtubeID     = regexp.MustCompile(`^[A-Za-z0-9_-]{11}$`)
	vimeoID       = regexp.MustCompile(`^[0-9]+$`)
	vimeoBareID   = regexp.MustCompile(`^[0-9]{6,}$`)
	xPostID       = regexp.MustCompile(`^[0-9]{10,}$`)
	broadcastPath = regexp.MustCompile(`^/i/broadcasts/([A-Za-z0-9]{13})/?$`)
	ispotPath     = regexp.MustCompile(`^/ad/([A-Za-z0-9]+)(?:/[^/]*)?/?$`)
	httpPrefix    = regexp.MustCompile(`(?i)^https?://`)
)

func parseURL(input string) *url.URL {
	if !httpPrefix.MatchString(input) {
		input = "https://" + input
	}
	u, err := url.Parse(input)
	if err != nil || u.Hostname() == "" || u.User != nil {
		return nil
	}
	return u
}

func pathParts(path string) []string {
	return strings.FieldsFunc(path, func(r rune) bool { return r == '/' })
}

// CanonicalURL returns the stable public URL for a stored provider identifier.
func CanonicalURL(contentType, sourceID string) string {
	switch contentType {
	case "youtube":
		return "https://www.youtube.com/watch?v=" + sourceID
	case "vimeo":
		return "https://vimeo.com/" + sourceID
	case "ispot":
		return "https://www.ispot.tv/ad/" + sourceID
	case "x":
		if strings.HasPrefix(sourceID, "broadcast:") {
			return "https://x.com/i/broadcasts/" + strings.TrimPrefix(sourceID, "broadcast:")
		}
		return "https://x.com/i/status/" + sourceID
	}
	return ""
}

// SourceID removes the provider prefix used for non-YouTube storage keys.
func SourceID(contentType, contentID string) string {
	return strings.TrimPrefix(contentID, contentType+":")
}

func contentFor(contentType, sourceID string) Content {
	id := sourceID
	if contentType != "youtube" {
		id = contentType + ":" + sourceID
	}
	return Content{contentType, sourceID, id, CanonicalURL(contentType, sourceID)}
}

// ParseContentInput accepts supported provider URLs and bare YouTube or Vimeo IDs.
func ParseContentInput(input string) (Content, bool) {
	input = strings.TrimSpace(input)
	if youtubeID.MatchString(input) {
		return contentFor("youtube", input), true
	}
	if vimeoBareID.MatchString(input) {
		return contentFor("vimeo", input), true
	}
	u := parseURL(input)
	if u == nil {
		return Content{}, false
	}
	host := strings.ToLower(u.Hostname())
	parts := pathParts(u.Path)
	switch host {
	case "youtu.be":
		if len(parts) > 0 && youtubeID.MatchString(parts[0]) {
			return contentFor("youtube", parts[0]), true
		}
	case "youtube.com", "www.youtube.com", "m.youtube.com":
		if id := u.Query().Get("v"); youtubeID.MatchString(id) {
			return contentFor("youtube", id), true
		}
		for i, part := range parts {
			if (part == "embed" || part == "shorts" || part == "live") && i+1 < len(parts) && youtubeID.MatchString(parts[i+1]) {
				return contentFor("youtube", parts[i+1]), true
			}
		}
	case "vimeo.com", "www.vimeo.com":
		for _, part := range parts {
			if vimeoID.MatchString(part) {
				return contentFor("vimeo", part), true
			}
		}
	case "player.vimeo.com":
		for i, part := range parts {
			if part == "video" && i+1 < len(parts) && vimeoID.MatchString(parts[i+1]) {
				return contentFor("vimeo", parts[i+1]), true
			}
		}
	case "ispot.tv", "www.ispot.tv":
		if match := ispotPath.FindStringSubmatch(u.Path); match != nil {
			return contentFor("ispot", match[1]), true
		}
	case "x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com":
		if match := broadcastPath.FindStringSubmatch(u.Path); match != nil {
			return contentFor("x", "broadcast:"+match[1]), true
		}
		for i, part := range parts {
			if (part == "status" || part == "statuses") && i+1 < len(parts) && xPostID.MatchString(parts[i+1]) {
				return contentFor("x", parts[i+1]), true
			}
		}
	}
	return Content{}, false
}

// FetchableURL preserves input query parameters and private Vimeo hashes when supplied.
func FetchableURL(input string, content Content) string {
	input = strings.TrimSpace(input)
	if httpPrefix.MatchString(input) || strings.HasPrefix(strings.ToLower(input), "www.") {
		return input
	}
	return content.CanonicalURL
}

func providerLabel(contentType string) string {
	switch contentType {
	case "youtube":
		return "YouTube"
	case "vimeo":
		return "Vimeo"
	case "x":
		return "X"
	case "ispot":
		return "iSpot"
	}
	return "Video"
}
