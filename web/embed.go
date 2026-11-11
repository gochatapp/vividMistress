package web

import (
	"embed"
	"io/fs"
	"net/http"
	"path"
	"strings"
)

//go:embed static
var staticFS embed.FS

//go:embed static/landing.html
var landingHTML string

//go:embed static/index.html
var indexHTML string

// AppPage returns the chat app page (same bytes as index.html), served at
// "/app" on the plain-HTTP listener and at "/" on the HTTPS listener.
func AppPage() []byte {
	return []byte(indexHTML)
}

// LandingPage returns the mic/chooser landing page served by the plain-HTTP
// listener. The HTTPS URL and mic availability are substituted into the
// {{HTTPS_URL}}, {{HTTPS_DISABLED}} and {{HTTPS_NOTE}} placeholders. When
// httpsURL is empty the Mic option is rendered as disabled.
func LandingPage(httpsURL string) []byte {
	page := landingHTML
	if strings.TrimSpace(httpsURL) == "" {
		page = strings.Replace(page, "{{HTTPS_URL}}", "#", 1)
		page = strings.Replace(page, "{{HTTPS_DISABLED}}", "disabled", 1)
		page = strings.Replace(page, "{{HTTPS_NOTE}}", "Voice input needs the HTTPS listener (start the server with -tls-addr).", 1)
	} else {
		page = strings.Replace(page, "{{HTTPS_URL}}", httpsURL, 1)
		page = strings.Replace(page, "{{HTTPS_DISABLED}}", "", 1)
		page = strings.Replace(page, "{{HTTPS_NOTE}}", "", 1)
	}
	return []byte(page)
}

// StaticHandler serves the embedded frontend assets.
func StaticHandler() http.Handler {
	sub, err := fs.Sub(staticFS, "static")
	if err != nil {
		panic(err)
	}
	return http.FileServer(http.FS(sub))
}

// ServeStatic serves a static file, falling back to index.html for SPA routes.
func ServeStatic(w http.ResponseWriter, r *http.Request) {
	// Clean the path and prevent directory traversal.
	p := path.Clean("/" + r.URL.Path)
	if p == "/" {
		p = "/index.html"
	}

	// If the requested file exists, serve it; otherwise serve index.html.
	if _, err := fs.Stat(staticFS, "static"+p); err == nil {
		StaticHandler().ServeHTTP(w, r)
		return
	}

	// SPA fallback: serve index.html for any non-API route.
	if !strings.HasPrefix(r.URL.Path, "/api/") {
		r2 := r.Clone(r.Context())
		r2.URL.Path = "/index.html"
		StaticHandler().ServeHTTP(w, r2)
		return
	}

	http.NotFound(w, r)
}