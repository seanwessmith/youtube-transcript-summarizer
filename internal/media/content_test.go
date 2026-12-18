package media

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestParseContentInput(t *testing.T) {
	tests := []struct {
		input string
		want  Content
	}{
		{"dQw4w9WgXcQ", contentFor("youtube", "dQw4w9WgXcQ")},
		{"https://youtu.be/dQw4w9WgXcQ?t=12", contentFor("youtube", "dQw4w9WgXcQ")},
		{"youtube.com/shorts/dQw4w9WgXcQ", contentFor("youtube", "dQw4w9WgXcQ")},
		{"https://www.youtube.com/watch?v=dQw4w9WgXcQ", contentFor("youtube", "dQw4w9WgXcQ")},
		{"https://player.vimeo.com/video/1194116856", contentFor("vimeo", "1194116856")},
		{"1194116856", contentFor("vimeo", "1194116856")},
		{"https://vimeo.com/1194116856?h=private", contentFor("vimeo", "1194116856")},
		{"https://www.ispot.tv/ad/AZdR/comcast-business-stuck-on-hold", contentFor("ispot", "AZdR")},
		{"https://twitter.com/i/web/status/2068710558975590739", contentFor("x", "2068710558975590739")},
		{"https://www.x.com/i/broadcasts/1AGRnZvqoEVGl/", contentFor("x", "broadcast:1AGRnZvqoEVGl")},
	}
	for _, tc := range tests {
		got, ok := ParseContentInput(tc.input)
		if !ok || got != tc.want {
			t.Errorf("%q: got %+v, %v, want %+v", tc.input, got, ok, tc.want)
		}
	}
	for _, input := range []string{
		"not a video", "https://example.com/watch?v=dQw4w9WgXcQ",
		"https://example.com/embed/dQw4w9WgXcQ", "https://example.com/ad/AZdR/test",
		"https://x.com/i/broadcasts/", "https://x.com/i/broadcasts/short",
		"https://x.com/i/broadcasts/1AGRnZvqoEVGl/extra",
	} {
		if got, ok := ParseContentInput(input); ok {
			t.Errorf("unexpected content for %q: %+v", input, got)
		}
	}
}

func TestStoredIDsAndFetchableURL(t *testing.T) {
	input := "https://vimeo.com/1194116856?h=private"
	c, _ := ParseContentInput(input)
	if FetchableURL(input, c) != input {
		t.Fatal("private URL parameters were dropped")
	}
	if FetchableURL("1194116856", c) != "https://vimeo.com/1194116856" {
		t.Fatal("bare ID was not canonicalized")
	}
	id := SourceID("x", "x:broadcast:1AGRnZvqoEVGl")
	if got := CanonicalURL("x", id); got != "https://x.com/i/broadcasts/1AGRnZvqoEVGl" {
		t.Fatal(got)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestFetchTitle(t *testing.T) {
	var endpoint string
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		endpoint = r.URL.String()
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"title":"  Example title  ","author_name":"Author"}`)), Header: make(http.Header)}, nil
	})}
	c := contentFor("youtube", "dQw4w9WgXcQ")
	if got := fetchTitle(context.Background(), client, c); got != "Example title" {
		t.Fatal(got)
	}
	if !strings.HasPrefix(endpoint, "https://www.youtube.com/oembed?") {
		t.Fatal(endpoint)
	}
	endpoint = ""
	if got := fetchTitle(context.Background(), client, contentFor("ispot", "AZdR")); got != "iSpot ad AZdR" || endpoint != "" {
		t.Fatal(got, endpoint)
	}
	client.Transport = roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 503, Body: io.NopCloser(strings.NewReader("")), Header: make(http.Header)}, nil
	})
	if got := fetchTitle(context.Background(), client, c); got != "YouTube video dQw4w9WgXcQ" {
		t.Fatal(got)
	}
}
