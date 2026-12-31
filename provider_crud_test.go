package main

import (
	"ais/providers"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestUpdateAndDeleteProviderAndModelHTTP(t *testing.T) {
	upstream := newFakeOpenAIServer(t, `{"ok":true}`)
	const token = "crud-token"

	store, provPath, envPath := writeTestFiles(t, &ProvidersFile{
		Providers: map[string]providers.ProviderConfig{
			"alpha": {
				Driver:         "openai",
				Endpoint:       upstream.URL,
				MaxConcurrency: 2,
				Weight:         0.5,
				Models: map[string][]providers.ModelSpec{
					"text/chat": {
						{ID: "m1", Reasoning: false},
						{ID: "m2", Reasoning: true},
					},
					"audio/tts": {
						{ID: "tts1", Reasoning: false},
					},
				},
			},
			"beta": {
				Driver:         "openai",
				Endpoint:       upstream.URL,
				MaxConcurrency: 2,
				Weight:         0.5,
				Models: map[string][]providers.ModelSpec{
					"text/chat": {{ID: "b1", Reasoning: false}},
				},
			},
		},
	}, &EnvFile{
		ReloadToken: token,
		Keys: map[string][]string{
			"alpha": {"ak1"},
			"beta":  {"bk1"},
		},
	})

	pf, ef, provs, _, err := store.Load()
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	db := NewJobDB()
	sched := NewScheduler(provs, pf.Server.MaxTrials)
	ts := httptest.NewServer(buildMux(store, sched, db, NewAuthState(ef.ReloadToken)))
	defer ts.Close()

	do := func(method, path, body string) *http.Response {
		req, _ := http.NewRequest(method, ts.URL+path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+token)
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", method, path, err)
		}
		return resp
	}

	// PATCH unknown provider -> 404.
	r := do(http.MethodPatch, "/providers/missing", `{"provider":{"weight":0.2}}`)
	r.Body.Close()
	if r.StatusCode != http.StatusNotFound {
		t.Fatalf("PATCH missing: got %d, want 404", r.StatusCode)
	}

	// PATCH existing provider updates weight, merges model, deduplicates keys.
	r = do(http.MethodPatch, "/providers/alpha", `{"provider":{"weight":0.8,"models":{"text/chat":[{"id":"m3","reasoning":true}]}},"api_keys":["ak1","ak2"]}`)
	var patchResp map[string]interface{}
	_ = json.NewDecoder(r.Body).Decode(&patchResp)
	r.Body.Close()
	if r.StatusCode != http.StatusOK || patchResp["added_keys"] != float64(1) {
		t.Fatalf("PATCH alpha: status=%d body=%+v", r.StatusCode, patchResp)
	}
	if !sched.HasAnyCapableProvider("text/chat", boolPtr(true)) {
		t.Fatal("expected scheduler to reflect updated alpha")
	}

	// DELETE single model (missing -> 404, existing -> 200, last in task_type cleans empty group).
	r = do(http.MethodDelete, "/providers/alpha/models?task_type=text/chat&id=nope", "")
	r.Body.Close()
	if r.StatusCode != http.StatusNotFound {
		t.Fatalf("DELETE missing model: got %d, want 404", r.StatusCode)
	}

	r = do(http.MethodDelete, "/providers/alpha/models?task_type=audio/tts&id=tts1", "")
	r.Body.Close()
	if r.StatusCode != http.StatusOK {
		t.Fatalf("DELETE tts1: got %d, want 200", r.StatusCode)
	}
	pfBytes, _ := os.ReadFile(provPath)
	var afterModelDel ProvidersFile
	_ = json.Unmarshal(pfBytes, &afterModelDel)
	if _, stillHasTTS := afterModelDel.Providers["alpha"].Models["audio/tts"]; stillHasTTS {
		t.Fatal("expected empty audio/tts group to be removed")
	}

	// DELETE provider with keep_keys=true keeps keys in env.json.
	r = do(http.MethodDelete, "/providers/beta?keep_keys=true", "")
	var delBeta map[string]interface{}
	_ = json.NewDecoder(r.Body).Decode(&delBeta)
	r.Body.Close()
	if r.StatusCode != http.StatusOK || delBeta["deleted_keys"] != float64(0) {
		t.Fatalf("DELETE beta keep_keys: status=%d body=%+v", r.StatusCode, delBeta)
	}
	efBytes, _ := os.ReadFile(envPath)
	var efAfterBeta EnvFile
	_ = json.Unmarshal(efBytes, &efAfterBeta)
	if len(efAfterBeta.Keys["beta"]) != 1 {
		t.Fatalf("expected beta key kept, got %v", efAfterBeta.Keys["beta"])
	}

	// DELETE provider (default) removes provider and its keys from env.json and scheduler.
	r = do(http.MethodDelete, "/providers/alpha", "")
	var delAlpha map[string]interface{}
	_ = json.NewDecoder(r.Body).Decode(&delAlpha)
	r.Body.Close()
	if r.StatusCode != http.StatusOK || delAlpha["deleted_keys"] != float64(2) {
		t.Fatalf("DELETE alpha: status=%d body=%+v", r.StatusCode, delAlpha)
	}
	efBytes, _ = os.ReadFile(envPath)
	var efAfterAlpha EnvFile
	_ = json.Unmarshal(efBytes, &efAfterAlpha)
	if _, stillHasAlpha := efAfterAlpha.Keys["alpha"]; stillHasAlpha {
		t.Fatal("expected alpha keys deleted from env.json")
	}
	if len(sched.ProviderSnapshots()) != 0 {
		t.Fatalf("expected 0 active providers after deleting both, got %v", sched.ProviderSnapshots())
	}

	// DELETE unknown provider -> 404.
	r = do(http.MethodDelete, "/providers/alpha", "")
	r.Body.Close()
	if r.StatusCode != http.StatusNotFound {
		t.Fatalf("DELETE alpha again: got %d, want 404", r.StatusCode)
	}
}
