package db

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestJSONStoreClientIsolation(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "jsonstore_test_*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	store, err := NewJSONStore(tmpDir)
	if err != nil {
		t.Fatalf("failed to create store: %v", err)
	}

	// 1. Save provider (shared)
	prov := Provider{
		ID:      "p1",
		Name:    "Test Provider",
		BaseURL: "http://localhost:11434",
		Type:    "ollama",
	}
	if err := store.SaveProvider(prov); err != nil {
		t.Fatalf("failed to save provider: %v", err)
	}

	// 2. Client A creates a conversation
	convA := Conversation{
		ID:        "conv_a1",
		Title:     "Chat A",
		Settings:  Settings{ProviderID: "p1", Model: "llama3", MaxTurns: 12},
		Messages:  []Message{{Role: "user", Content: "Hello from A"}},
		UpdatedAt: 100,
	}
	if err := store.SaveConversation("client_a", convA); err != nil {
		t.Fatalf("failed to save conversation for client_a: %v", err)
	}

	// 3. Client B creates a conversation
	convB := Conversation{
		ID:        "conv_b1",
		Title:     "Chat B",
		Settings:  Settings{ProviderID: "p1", Model: "llama3", MaxTurns: 12},
		Messages:  []Message{{Role: "user", Content: "Hello from B"}},
		UpdatedAt: 200,
	}
	if err := store.SaveConversation("client_b", convB); err != nil {
		t.Fatalf("failed to save conversation for client_b: %v", err)
	}

	// 4. Verify Client A only lists its own conversations
	sumsA, err := store.ListConversations("client_a")
	if err != nil {
		t.Fatalf("failed to list client_a convs: %v", err)
	}
	if len(sumsA) != 1 || sumsA[0].ID != "conv_a1" {
		t.Fatalf("expected client_a to have conv_a1, got %+v", sumsA)
	}

	// 5. Verify Client B only lists its own conversations
	sumsB, err := store.ListConversations("client_b")
	if err != nil {
		t.Fatalf("failed to list client_b convs: %v", err)
	}
	if len(sumsB) != 1 || sumsB[0].ID != "conv_b1" {
		t.Fatalf("expected client_b to have conv_b1, got %+v", sumsB)
	}

	// 6. Verify ListAllConversations returns both
	all, err := store.ListAllConversations()
	if err != nil {
		t.Fatalf("failed to list all convs: %v", err)
	}
	if len(all) != 2 {
		t.Fatalf("expected 2 conversations across all clients, got %d", len(all))
	}

	// 7. Verify Client A clear conversations does not delete Client B's
	if err := store.ClearConversations("client_a"); err != nil {
		t.Fatalf("failed to clear client_a convs: %v", err)
	}
	sumsAAfter, _ := store.ListConversations("client_a")
	if len(sumsAAfter) != 0 {
		t.Fatalf("expected client_a to have 0 conversations, got %d", len(sumsAAfter))
	}
	sumsBAfter, _ := store.ListConversations("client_b")
	if len(sumsBAfter) != 1 {
		t.Fatalf("expected client_b to still have 1 conversation, got %d", len(sumsBAfter))
	}
}

func TestJSONStoreLegacyMigration(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "jsonstore_mig_test_*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	// Create legacy v1 layout:
	// <tmpDir>/conversations/legacy_conv.json
	// <tmpDir>/settings.json
	// <tmpDir>/system_prompts.json
	legacyConvDir := filepath.Join(tmpDir, "conversations")
	if err := os.MkdirAll(legacyConvDir, 0o755); err != nil {
		t.Fatalf("failed to create legacy conv dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(legacyConvDir, "c1.json"), []byte(`{"id":"c1","title":"Legacy Chat","settings":{},"messages":[],"updated_at":10}`), 0o644); err != nil {
		t.Fatalf("failed to write legacy conv: %v", err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, "settings.json"), []byte(`{"default_system_prompt_id":"p1","voice":true,"voice_speed":4}`), 0o644); err != nil {
		t.Fatalf("failed to write legacy settings: %v", err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, "system_prompts.json"), []byte(`[{"id":"p1","name":"Legacy Prompt","content":"prompt"}]`), 0o644); err != nil {
		t.Fatalf("failed to write legacy system prompts: %v", err)
	}

	store, err := NewJSONStore(tmpDir)
	if err != nil {
		t.Fatalf("failed to create store: %v", err)
	}

	// First client accesses storage -> claims legacy data
	convs, err := store.ListConversations("first_client")
	if err != nil {
		t.Fatalf("failed to list conversations for first_client: %v", err)
	}
	if len(convs) != 1 || convs[0].ID != "c1" {
		t.Fatalf("expected first_client to claim legacy conv c1, got %+v", convs)
	}

	settings, err := store.GetAppSettings("first_client")
	if err != nil {
		t.Fatalf("failed to get app settings for first_client: %v", err)
	}
	if !settings.Voice || settings.VoiceSpeed != 4 {
		t.Fatalf("expected first_client to claim voice settings, got %+v", settings)
	}

	prompts, err := store.ListSystemPrompts("first_client")
	if err != nil {
		t.Fatalf("failed to get system prompts for first_client: %v", err)
	}
	if len(prompts) != 1 || prompts[0].Name != "Legacy Prompt" {
		t.Fatalf("expected first_client to claim legacy prompt, got %+v", prompts)
	}

	// Second client connects -> gets clean/isolated data
	convs2, _ := store.ListConversations("second_client")
	if len(convs2) != 0 {
		t.Fatalf("expected second_client to have 0 conversations, got %d", len(convs2))
	}
}
func TestJSONStoreProvidersOutsideDataDir(t *testing.T) {
	root, err := os.MkdirTemp("", "jsonstore_providers_test_*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(root)

	dataDir := filepath.Join(root, "data")
	providersPath := filepath.Join(root, DefaultProvidersFilename)
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatalf("failed to create data dir: %v", err)
	}

	// Seed the legacy in-data-dir location with an existing endpoint.
	legacy := filepath.Join(dataDir, DefaultProvidersFilename)
	legacyJSON := `[{"id":"p1","name":"Legacy Rig","base_url":"http://192.168.1.50:11434","type":"ollama","api_key":"secret"}]`
	if err := os.WriteFile(legacy, []byte(legacyJSON), 0o644); err != nil {
		t.Fatalf("failed to write legacy providers file: %v", err)
	}

	store, err := NewJSONStoreWithProviders(dataDir, providersPath)
	if err != nil {
		t.Fatalf("failed to create store: %v", err)
	}
	if got := store.ProvidersPath(); got != filepath.Clean(providersPath) {
		t.Fatalf("expected providers path %s, got %s", providersPath, got)
	}

	// The legacy file is moved out of the data dir into the configured path.
	if fileExists(legacy) {
		t.Fatalf("expected legacy %s to be moved away", legacy)
	}
	if !fileExists(providersPath) {
		t.Fatalf("expected providers at %s", providersPath)
	}
	all, err := store.ListProviders()
	if err != nil {
		t.Fatalf("failed to list providers: %v", err)
	}
	if len(all) != 1 || all[0].ID != "p1" || all[0].APIKey != "secret" {
		t.Fatalf("expected migrated provider p1, got %+v", all)
	}

	// New providers are written to the relocated file, not the data dir.
	if err := store.SaveProvider(Provider{ID: "p2", Name: "Local Rig", BaseURL: "http://localhost:11434", Type: "ollama"}); err != nil {
		t.Fatalf("failed to save provider: %v", err)
	}
	if fileExists(filepath.Join(dataDir, DefaultProvidersFilename)) {
		t.Fatalf("expected no providers file inside the data dir")
	}

	// A fresh store pointed at the same file sees both providers.
	reopened, err := NewJSONStoreWithProviders(dataDir, providersPath)
	if err != nil {
		t.Fatalf("failed to reopen store: %v", err)
	}
	all, err = reopened.ListProviders()
	if err != nil {
		t.Fatalf("failed to list providers after reopen: %v", err)
	}
	if len(all) != 2 {
		t.Fatalf("expected 2 providers after reopen, got %+v", all)
	}
}

func TestJSONStoreDefaultProvidersPath(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "jsonstore_defaultprov_test_*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	// An empty path (and the legacy constructor) keeps the file in the data dir.
	store, err := NewJSONStoreWithProviders(tmpDir, "")
	if err != nil {
		t.Fatalf("failed to create store: %v", err)
	}
	if want := filepath.Join(tmpDir, DefaultProvidersFilename); store.ProvidersPath() != want {
		t.Fatalf("expected providers path %s, got %s", want, store.ProvidersPath())
	}
	if err := store.SaveProvider(Provider{ID: "p1", Name: "P", BaseURL: "http://localhost:11434", Type: "ollama"}); err != nil {
		t.Fatalf("failed to save provider: %v", err)
	}
	legacyStore, err := NewJSONStore(tmpDir)
	if err != nil {
		t.Fatalf("failed to create legacy-layout store: %v", err)
	}
	all, err := legacyStore.ListProviders()
	if err != nil {
		t.Fatalf("failed to list providers: %v", err)
	}
	if len(all) != 1 || all[0].ID != "p1" {
		t.Fatalf("expected legacy layout to find provider p1, got %+v", all)
	}
}

func TestJSONStoreProvidersReloadFromDisk(t *testing.T) {
	root, err := os.MkdirTemp("", "jsonstore_reload_test_*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(root)

	dataDir := filepath.Join(root, "data")
	providersPath := filepath.Join(root, DefaultProvidersFilename)
	write := func(content string) {
		t.Helper()
		if err := os.WriteFile(providersPath, []byte(content), 0o644); err != nil {
			t.Fatalf("failed to write providers file: %v", err)
		}
		// Ensure a fresh mtime even on filesystems with coarse timestamps.
		future := time.Now().Add(time.Second)
		if err := os.Chtimes(providersPath, future, future); err != nil {
			t.Fatalf("failed to touch providers file: %v", err)
		}
	}

	write(`[{"id":"p1","name":"Rig","base_url":"http://localhost:11434","type":"ollama","api_key":"old"}]`)
	store, err := NewJSONStoreWithProviders(dataDir, providersPath)
	if err != nil {
		t.Fatalf("failed to create store: %v", err)
	}

	// A hand-edited key must be picked up without restarting the server.
	write(`[{"id":"p1","name":"Rig","base_url":"http://localhost:11434","type":"ollama","api_key":"new"}]`)
	p, err := store.GetProvider("p1")
	if err != nil {
		t.Fatalf("failed to get provider: %v", err)
	}
	if p.APIKey != "new" {
		t.Fatalf("expected reloaded key \"new\", got %q", p.APIKey)
	}

	// A half-written (invalid) file must not wipe the in-memory providers.
	write(`[{"id":"p1","name":"Rig",`)
	p, err = store.GetProvider("p1")
	if err != nil {
		t.Fatalf("expected providers to survive an invalid file, got %v", err)
	}
	if p.APIKey != "new" {
		t.Fatalf("expected key to stay \"new\", got %q", p.APIKey)
	}

	// Saving one provider merges onto the file instead of clobbering it.
	write(`[{"id":"p1","name":"Rig","base_url":"http://localhost:11434","type":"ollama","api_key":"new"},{"id":"p2","name":"Cloud","base_url":"https://api.ollama.com","type":"ollama","api_key":"cloud"}]`)
	if err := store.SaveProvider(Provider{ID: "p3", Name: "Third", BaseURL: "http://localhost:1234", Type: "llamacpp"}); err != nil {
		t.Fatalf("failed to save provider: %v", err)
	}
	all, err := store.ListProviders()
	if err != nil {
		t.Fatalf("failed to list providers: %v", err)
	}
	if len(all) != 3 {
		t.Fatalf("expected 3 providers after merge, got %+v", all)
	}
	for _, got := range all {
		if got.ID == "p2" && got.APIKey != "cloud" {
			t.Fatalf("expected hand-added provider p2 to survive the save, got %+v", got)
		}
	}
}
