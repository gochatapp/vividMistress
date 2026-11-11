package main

import (
	"flag"
	"log"
	"net"
	"os"
	"path/filepath"
	"strings"

	"pi-chat-gateway/internal/db"
	"pi-chat-gateway/internal/llm"
	"pi-chat-gateway/internal/server"
)

func main() {
	addr := flag.String("addr", ":8080", "HTTP listen address")
	dataDir := flag.String("data", "./data", "data directory for JSON storage")
	providersFile := flag.String("providers", db.DefaultProvidersFilename, "JSON file holding the shared LLM provider endpoints (base URLs + API keys); kept outside the data dir so it can be copied on its own")
	rolesDir := flag.String("roles", server.DefaultRolesDir, "directory containing role .txt files")
	model := flag.String("model", server.DefaultModel, "default Ollama model name")
	llmDump := flag.String("llm-dump", "", "if set, directory where raw LLM requests/responses are dumped")
	tlsOn := flag.Bool("tls", false, "serve HTTPS (needed for phone mic over LAN)")
	certFile := flag.String("cert", "./cert.pem", "TLS cert file (auto-created if missing with -tls)")
	keyFile := flag.String("key", "./key.pem", "TLS key file (auto-created if missing with -tls)")
	tlsAddr := flag.String("tls-addr", ":8443", "HTTPS listen address (phone mic over LAN). Empty = HTTP only")
	flag.Parse()

	if err := os.MkdirAll(*dataDir, 0o755); err != nil {
		log.Fatalf("failed to create data dir: %v", err)
	}

	store, err := db.NewJSONStoreWithProviders(*dataDir, *providersFile)
	if err != nil {
		log.Fatalf("failed to init store: %v", err)
	}

	llmClient := llm.NewClient()
	if *llmDump != "" {
		if err := os.MkdirAll(*llmDump, 0o755); err != nil {
			log.Fatalf("failed to create llm dump dir: %v", err)
		}
		llmClient.DumpDir = *llmDump
		log.Printf("llm dump enabled: %s", filepath.Clean(*llmDump))
	}

	cfg := server.DefaultConfig()
	cfg.RolesDir = *rolesDir
	cfg.Model = *model
	cfg.ProvidersPath = *providersFile
	cfg.TLSPort = portFromAddr(*tlsAddr)

	if *tlsAddr != "" {
		if err := server.EnsureSelfSignedCert(*certFile, *keyFile, nil); err != nil {
			log.Fatalf("failed to create TLS cert: %v", err)
		}
		if *tlsOn && *tlsAddr == *addr {
			log.Fatalf("-tls-addr (%s) must differ from -addr (%s): one is HTTP, one is HTTPS", *tlsAddr, *addr)
		}
		go func() {
			log.Printf("Vivid Mistress HTTPS (mic for phones) on %s — open https://<this-PC-LAN-IP>%s then Advanced > Proceed.", *tlsAddr, *tlsAddr)
			if err := server.RunTLSWithConfig(*tlsAddr, store, llmClient, cfg, *certFile, *keyFile); err != nil {
				log.Fatalf("HTTPS server error: %v", err)
			}
		}()
	}
	if *tlsOn {
		if err := server.EnsureSelfSignedCert(*certFile, *keyFile, nil); err != nil {
			log.Fatalf("failed to create TLS cert: %v", err)
		}
		log.Printf("Vivid Mistress listening (HTTPS) on %s (data: %s, providers: %s, roles: %s, model: %s)",
			*addr, filepath.Clean(*dataDir), filepath.Clean(*providersFile), filepath.Clean(*rolesDir), *model)
		log.Printf("On Android Chrome open https://<this-PC-LAN-IP>%s then Advanced > Proceed (self-signed), then tap MIC.", *addr)
		if err := server.RunTLSWithConfig(*addr, store, llmClient, cfg, *certFile, *keyFile); err != nil {
			log.Fatalf("server error: %v", err)
		}
		return
	}
	log.Printf("Vivid Mistress listening on %s (data: %s, providers: %s, roles: %s, model: %s)",
		*addr, filepath.Clean(*dataDir), filepath.Clean(*providersFile), filepath.Clean(*rolesDir), *model)
	if err := server.RunWithConfig(*addr, store, llmClient, cfg); err != nil {
		log.Fatalf("server error: %v", err)
	}
}

// portFromAddr extracts the port from a listen address like ":8443" or
// "0.0.0.0:8443". Returns "" when tlsAddr is empty or has no usable port.
func portFromAddr(tlsAddr string) string {
	tlsAddr = strings.TrimSpace(tlsAddr)
	if tlsAddr == "" {
		return ""
	}
	if _, port, err := net.SplitHostPort(tlsAddr); err == nil {
		return strings.TrimSpace(port)
	}
	// Bare port like "8443" (no colon): SplitHostPort rejects it.
	if strings.Trim(tlsAddr, ":") == tlsAddr {
		return tlsAddr
	}
	return strings.TrimPrefix(tlsAddr, ":")
}
