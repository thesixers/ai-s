package main

import (
	"ais/providers"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
)

const (
	defaultProvidersPath = "config/providers.json"
	defaultEnvPath       = "config/env.json"

	defaultServerPort             = 8000
	defaultJobTTLMinutes          = 15
	defaultCleanupIntervalSeconds = 60
	defaultMaxTrials              = 4
	defaultTimeoutSeconds         = 30
	defaultRateLimitSeconds       = 60
	defaultRetryDelaySeconds      = 2

	providersFilePerm os.FileMode = 0o644
	envFilePerm       os.FileMode = 0o600
)

var providerNamePattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]*$`)

// configValidationError marks invalid configuration input (mapped to HTTP 400).
type configValidationError struct {
	msg string
}

func (e *configValidationError) Error() string {
	return e.msg
}

func validationErr(format string, args ...interface{}) error {
	return &configValidationError{msg: fmt.Sprintf(format, args...)}
}

func isValidationError(err error) bool {
	var target *configValidationError
	return errors.As(err, &target)
}

// configNotFoundError marks a missing provider/model lookup (mapped to HTTP 404).
type configNotFoundError struct {
	msg string
}

func (e *configNotFoundError) Error() string {
	return e.msg
}

func notFoundErr(format string, args ...interface{}) error {
	return &configNotFoundError{msg: fmt.Sprintf(format, args...)}
}

func isNotFoundError(err error) bool {
	var target *configNotFoundError
	return errors.As(err, &target)
}

// ServerConfig holds HTTP server and scheduler settings from config/providers.json.
type ServerConfig struct {
	Port                   int `json:"port"`
	JobTTLMinutes          int `json:"job_ttl_minutes"`
	CleanupIntervalSeconds int `json:"cleanup_interval_seconds"`
	MaxTrials              int `json:"max_trials"`
}

// DefaultsConfig holds default per-provider timings from config/providers.json.
type DefaultsConfig struct {
	TimeoutSeconds    int `json:"timeout_seconds"`
	RateLimitSeconds  int `json:"rate_limit_seconds"`
	RetryDelaySeconds int `json:"retry_delay_seconds"`
}

// ProvidersFile represents config/providers.json.
type ProvidersFile struct {
	Server    ServerConfig                        `json:"server"`
	Defaults  DefaultsConfig                      `json:"defaults"`
	Providers map[string]providers.ProviderConfig `json:"providers"`
}

// EnvFile represents config/env.json (secrets, written with mode 0600).
type EnvFile struct {
	ReloadToken string              `json:"reload_token"`
	Keys        map[string][]string `json:"keys"`
}

// ProviderPatch carries optional fields for creating or patching a provider via POST /providers.
type ProviderPatch struct {
	Enabled           *bool                            `json:"enabled,omitempty"`
	Driver            *string                          `json:"driver,omitempty"`
	Endpoint          *string                          `json:"endpoint,omitempty"`
	Auth              *providers.AuthConfig            `json:"auth,omitempty"`
	Headers           map[string]string                `json:"headers,omitempty"`
	MaxConcurrency    *int                             `json:"max_concurrency,omitempty"`
	Weight            *float64                         `json:"weight,omitempty"`
	TimeoutSeconds    *int                             `json:"timeout_seconds,omitempty"`
	RateLimitSeconds  *int                             `json:"rate_limit_seconds,omitempty"`
	RetryDelaySeconds *int                             `json:"retry_delay_seconds,omitempty"`
	DefaultParams     map[string]interface{}           `json:"default_params,omitempty"`
	ErrorRules        []providers.ErrorRule            `json:"error_rules,omitempty"`
	Models            map[string][]providers.ModelSpec `json:"models,omitempty"`
}

// UpsertProviderRequest is the JSON payload for POST /providers.
type UpsertProviderRequest struct {
	Name     string         `json:"name"`
	Provider *ProviderPatch `json:"provider,omitempty"`
	APIKeys  []string       `json:"api_keys,omitempty"`
}

// UpdateProviderRequest is the JSON payload for PATCH /providers/{name}.
type UpdateProviderRequest struct {
	Provider *ProviderPatch `json:"provider,omitempty"`
	APIKeys  []string       `json:"api_keys,omitempty"`
}

// DeleteResult holds the outcome and rebuilt runtime state of a provider delete operation.
type DeleteResult struct {
	Name        string
	DeletedKeys int
	Warnings    []string
	Server      ServerConfig
	ReloadToken string
	Providers   map[string]providers.Provider
}

// UpsertResult holds the outcome and rebuilt runtime state of an upsert operation.
type UpsertResult struct {
	Name        string
	Created     bool
	AddedKeys   int
	Warnings    []string
	Server      ServerConfig
	ReloadToken string
	Providers   map[string]providers.Provider
}

// ConfigStore manages reading, validating, and atomically persisting providers.json and env.json.
type ConfigStore struct {
	mu            sync.Mutex
	providersPath string
	envPath       string
}

// NewConfigStore creates a ConfigStore pointing to the supplied paths (or defaults when empty).
func NewConfigStore(providersPath, envPath string) *ConfigStore {
	if strings.TrimSpace(providersPath) == "" {
		providersPath = defaultProvidersPath
	}
	if strings.TrimSpace(envPath) == "" {
		envPath = defaultEnvPath
	}
	return &ConfigStore{
		providersPath: providersPath,
		envPath:       envPath,
	}
}

// Load reads providers.json and env.json from disk, validates them, and constructs active providers.
func (s *ConfigStore) Load() (*ProvidersFile, *EnvFile, map[string]providers.Provider, []string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadLocked()
}

func (s *ConfigStore) loadLocked() (*ProvidersFile, *EnvFile, map[string]providers.Provider, []string, error) {
	pf, err := loadProvidersFile(s.providersPath)
	if err != nil {
		return nil, nil, nil, nil, err
	}

	ef, err := loadEnvFile(s.envPath)
	if err != nil {
		return nil, nil, nil, nil, err
	}

	provs, warnings, err := BuildRuntimeConfig(pf, ef)
	if err != nil {
		return nil, nil, nil, nil, err
	}

	return pf, ef, provs, warnings, nil
}

func loadProvidersFile(path string) (*ProvidersFile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read providers config %q: %w", path, err)
	}

	var pf ProvidersFile
	if err := json.Unmarshal(data, &pf); err != nil {
		return nil, validationErr("failed to parse providers config json: %v", err)
	}

	if pf.Providers == nil {
		pf.Providers = make(map[string]providers.ProviderConfig)
	}

	normalized, err := normalizeProvidersMap(pf.Providers)
	if err != nil {
		return nil, err
	}
	pf.Providers = normalized

	srv, def, err := normalizeServerAndDefaults(pf.Server, pf.Defaults)
	if err != nil {
		return nil, err
	}
	pf.Server = srv
	pf.Defaults = def

	return &pf, nil
}

func loadEnvFile(path string) (*EnvFile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return &EnvFile{Keys: make(map[string][]string)}, nil
		}
		return nil, fmt.Errorf("failed to read env config %q: %w", path, err)
	}

	var ef EnvFile
	if err := json.Unmarshal(data, &ef); err != nil {
		// Do not echo raw JSON content in errors (may contain secrets).
		return nil, validationErr("failed to parse env config json")
	}

	ef.ReloadToken = strings.TrimSpace(ef.ReloadToken)
	normalized, err := normalizeKeysMap(ef.Keys)
	if err != nil {
		return nil, err
	}
	ef.Keys = normalized

	return &ef, nil
}

func normalizeServerAndDefaults(srv ServerConfig, def DefaultsConfig) (ServerConfig, DefaultsConfig, error) {
	if srv.Port == 0 {
		srv.Port = defaultServerPort
	} else if srv.Port < 0 || srv.Port > 65535 {
		return srv, def, validationErr("server.port must be between 1 and 65535")
	}

	if srv.JobTTLMinutes == 0 {
		srv.JobTTLMinutes = defaultJobTTLMinutes
	} else if srv.JobTTLMinutes < 0 {
		return srv, def, validationErr("server.job_ttl_minutes must be >= 0")
	}

	if srv.CleanupIntervalSeconds == 0 {
		srv.CleanupIntervalSeconds = defaultCleanupIntervalSeconds
	} else if srv.CleanupIntervalSeconds < 0 {
		return srv, def, validationErr("server.cleanup_interval_seconds must be >= 0")
	}

	if srv.MaxTrials == 0 {
		srv.MaxTrials = defaultMaxTrials
	} else if srv.MaxTrials < 0 {
		return srv, def, validationErr("server.max_trials must be >= 0")
	}

	if def.TimeoutSeconds == 0 {
		def.TimeoutSeconds = defaultTimeoutSeconds
	} else if def.TimeoutSeconds < 0 {
		return srv, def, validationErr("defaults.timeout_seconds must be >= 0")
	}

	if def.RateLimitSeconds == 0 {
		def.RateLimitSeconds = defaultRateLimitSeconds
	} else if def.RateLimitSeconds < 0 {
		return srv, def, validationErr("defaults.rate_limit_seconds must be >= 0")
	}

	if def.RetryDelaySeconds == 0 {
		def.RetryDelaySeconds = defaultRetryDelaySeconds
	} else if def.RetryDelaySeconds < 0 {
		return srv, def, validationErr("defaults.retry_delay_seconds must be >= 0")
	}

	return srv, def, nil
}

func normalizeProviderName(raw string) (string, error) {
	name := strings.ToLower(strings.TrimSpace(raw))
	if name == "" {
		return "", validationErr("provider name must not be empty")
	}
	if !providerNamePattern.MatchString(name) {
		return "", validationErr("invalid provider name %q: must match %s", raw, providerNamePattern.String())
	}
	return name, nil
}

func normalizeProvidersMap(in map[string]providers.ProviderConfig) (map[string]providers.ProviderConfig, error) {
	out := make(map[string]providers.ProviderConfig, len(in))
	for rawName, cfg := range in {
		name, err := normalizeProviderName(rawName)
		if err != nil {
			return nil, err
		}
		if _, exists := out[name]; exists {
			return nil, validationErr("duplicate provider name after normalization: %q", name)
		}
		cfg.Name = name
		out[name] = cfg
	}
	return out, nil
}

func normalizeKeysMap(in map[string][]string) (map[string][]string, error) {
	out := make(map[string][]string, len(in))
	for rawName, rawKeys := range in {
		name, err := normalizeProviderName(rawName)
		if err != nil {
			return nil, err
		}
		if _, exists := out[name]; exists {
			return nil, validationErr("duplicate provider key entry after normalization: %q", name)
		}
		out[name] = cleanKeys(rawKeys)
	}
	return out, nil
}

func cleanKeys(raw []string) []string {
	seen := make(map[string]bool, len(raw))
	out := make([]string, 0, len(raw))
	for _, k := range raw {
		trimmed := strings.TrimSpace(k)
		if trimmed == "" || seen[trimmed] {
			continue
		}
		seen[trimmed] = true
		out = append(out, trimmed)
	}
	return out
}

// BuildRuntimeConfig validates pf and ef, applies defaults, skips disabled/weight-0/keyless providers
// with warnings, and instantiates all active providers.
func BuildRuntimeConfig(pf *ProvidersFile, ef *EnvFile) (map[string]providers.Provider, []string, error) {
	if pf == nil {
		return nil, nil, validationErr("providers config must not be nil")
	}
	if ef == nil {
		ef = &EnvFile{Keys: make(map[string][]string)}
	}

	_, defaults, err := normalizeServerAndDefaults(pf.Server, pf.Defaults)
	if err != nil {
		return nil, nil, err
	}

	normProvs, err := normalizeProvidersMap(pf.Providers)
	if err != nil {
		return nil, nil, err
	}

	normKeys, err := normalizeKeysMap(ef.Keys)
	if err != nil {
		return nil, nil, err
	}

	var warnings []string

	// Warn on orphan key entries that do not match any configured provider.
	keyNames := sortedMapKeys(normKeys)
	for _, name := range keyNames {
		if _, ok := normProvs[name]; !ok {
			warnings = append(warnings, fmt.Sprintf("orphan keys in env.json for unknown provider %q (ignored)", name))
		}
	}

	built := make(map[string]providers.Provider)
	provNames := sortedMapKeys(normProvs)
	for _, name := range provNames {
		cfg := normProvs[name]
		cfg.Name = name

		if cfg.TimeoutSeconds == 0 {
			cfg.TimeoutSeconds = defaults.TimeoutSeconds
		}
		if cfg.RateLimitSeconds == 0 {
			cfg.RateLimitSeconds = defaults.RateLimitSeconds
		}
		if cfg.RetryDelaySeconds == 0 {
			cfg.RetryDelaySeconds = defaults.RetryDelaySeconds
		}

		if err := validateProviderSchema(cfg); err != nil {
			return nil, nil, err
		}

		if cfg.Enabled != nil && !*cfg.Enabled {
			warnings = append(warnings, fmt.Sprintf("provider %q is disabled (skipped)", name))
			continue
		}

		if cfg.Weight == 0 {
			warnings = append(warnings, fmt.Sprintf("provider %q has weight 0 (ignored)", name))
			continue
		}

		keys := normKeys[name]
		authType := strings.ToLower(strings.TrimSpace(cfg.Auth.Type))
		if authType != "none" && len(keys) == 0 {
			warnings = append(warnings, fmt.Sprintf("provider %q has no API keys configured (skipped)", name))
			continue
		}

		if authType == "none" {
			cfg.APIKeys = nil
		} else {
			cfg.APIKeys = keys
		}

		p, err := providers.NewProvider(cfg)
		if err != nil {
			return nil, nil, validationErr("failed to initialize provider %q: %v", name, err)
		}
		built[name] = p
	}

	return built, warnings, nil
}

func validateProviderSchema(cfg providers.ProviderConfig) error {
	if !providers.IsValidDriver(cfg.Driver) {
		return validationErr(
			"provider %q has invalid driver %q (supported: %s)",
			cfg.Name, cfg.Driver, strings.Join(providers.SupportedDrivers(), ", "),
		)
	}
	if strings.TrimSpace(cfg.Endpoint) == "" {
		return validationErr("provider %q must have a non-empty endpoint", cfg.Name)
	}
	if cfg.MaxConcurrency <= 0 {
		return validationErr("provider %q must have max_concurrency > 0", cfg.Name)
	}
	if math.IsNaN(cfg.Weight) || math.IsInf(cfg.Weight, 0) || cfg.Weight < 0 {
		return validationErr("provider %q must have a finite weight >= 0", cfg.Name)
	}
	if cfg.TimeoutSeconds < 0 {
		return validationErr("provider %q must have timeout_seconds >= 0", cfg.Name)
	}
	if cfg.RateLimitSeconds < 0 {
		return validationErr("provider %q must have rate_limit_seconds >= 0", cfg.Name)
	}
	if cfg.RetryDelaySeconds < 0 {
		return validationErr("provider %q must have retry_delay_seconds >= 0", cfg.Name)
	}
	for taskType, specs := range cfg.Models {
		if strings.TrimSpace(taskType) == "" {
			return validationErr("provider %q has an empty task_type in models", cfg.Name)
		}
		for _, spec := range specs {
			if strings.TrimSpace(spec.ID) == "" {
				return validationErr("provider %q model in task_type %q must have a non-empty id", cfg.Name, taskType)
			}
		}
	}
	return nil
}

// UpsertProvider creates or updates a provider in providers.json and/or appends deduplicated API keys
// in env.json after validating the full resulting configuration.
func (s *ConfigStore) UpsertProvider(req UpsertProviderRequest) (created bool, addedKeys int, warnings []string, err error) {
	res, err := s.UpsertProviderAndBuild(req)
	if err != nil {
		return false, 0, nil, err
	}
	return res.Created, res.AddedKeys, res.Warnings, nil
}

// UpsertProviderAndBuild performs the same operation as UpsertProvider while also returning the
// rebuilt runtime state under the same store lock so callers can swap without a race window.
func (s *ConfigStore) UpsertProviderAndBuild(req UpsertProviderRequest) (*UpsertResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	name, err := normalizeProviderName(req.Name)
	if err != nil {
		return nil, err
	}

	pf, err := loadProvidersFile(s.providersPath)
	if err != nil {
		return nil, err
	}

	ef, err := loadEnvFile(s.envPath)
	if err != nil {
		return nil, err
	}

	existingCfg, exists := pf.Providers[name]
	created := !exists
	providersChanged := false
	envChanged := false

	if created {
		if req.Provider == nil {
			return nil, validationErr("provider configuration is required when creating new provider %q", name)
		}
		cfg := providers.ProviderConfig{Name: name}
		if err := applyProviderPatch(&cfg, req.Provider); err != nil {
			return nil, validationErr("provider %q: %v", name, err)
		}
		pf.Providers[name] = cfg
		providersChanged = true
	} else if req.Provider != nil {
		cfg := cloneProviderConfig(existingCfg)
		cfg.Name = name
		if err := applyProviderPatch(&cfg, req.Provider); err != nil {
			return nil, validationErr("provider %q: %v", name, err)
		}
		pf.Providers[name] = cfg
		providersChanged = true
	}

	incomingKeys := cleanKeys(req.APIKeys)
	addedKeys := 0
	if len(incomingKeys) > 0 {
		existingKeys := cleanKeys(ef.Keys[name])
		seen := make(map[string]bool, len(existingKeys))
		for _, k := range existingKeys {
			seen[k] = true
		}
		for _, k := range incomingKeys {
			if seen[k] {
				continue
			}
			existingKeys = append(existingKeys, k)
			seen[k] = true
			addedKeys++
		}
		if addedKeys > 0 {
			ef.Keys[name] = existingKeys
			envChanged = true
		}
	}

	if !created && !providersChanged && !envChanged && len(req.APIKeys) == 0 {
		return nil, validationErr("nothing to update for provider %q", name)
	}

	// Validate the entire resulting config before touching disk.
	built, warnings, err := BuildRuntimeConfig(pf, ef)
	if err != nil {
		return nil, err
	}

	// Persist atomically; snapshot previous providers.json bytes in case env.json write fails.
	var prevProvidersBytes []byte
	prevProvidersExisted := false
	if providersChanged && envChanged {
		if b, readErr := os.ReadFile(s.providersPath); readErr == nil {
			prevProvidersBytes = b
			prevProvidersExisted = true
		}
	}

	if providersChanged {
		if err := writeJSONAtomic(s.providersPath, pf, providersFilePerm); err != nil {
			return nil, fmt.Errorf("failed to write providers config: %w", err)
		}
	}

	if envChanged {
		if err := writeJSONAtomic(s.envPath, ef, envFilePerm); err != nil {
			if providersChanged {
				if prevProvidersExisted {
					_ = os.WriteFile(s.providersPath, prevProvidersBytes, providersFilePerm)
				} else {
					_ = os.Remove(s.providersPath)
				}
			}
			return nil, fmt.Errorf("failed to write env config: %w", err)
		}
	}

	return &UpsertResult{
		Name:        name,
		Created:     created,
		AddedKeys:   addedKeys,
		Warnings:    warnings,
		Server:      pf.Server,
		ReloadToken: ef.ReloadToken,
		Providers:   built,
	}, nil
}

// UpdateProviderAndBuild patches an existing provider (returning 404 if absent), appends
// deduplicated API keys if supplied, validates, persists atomically, and rebuilds runtime state.
func (s *ConfigStore) UpdateProviderAndBuild(rawName string, req UpdateProviderRequest) (*UpsertResult, error) {
	name, err := normalizeProviderName(rawName)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	pf, err := loadProvidersFile(s.providersPath)
	if err != nil {
		return nil, err
	}
	if _, exists := pf.Providers[name]; !exists {
		return nil, notFoundErr("provider %q not found", name)
	}

	ef, err := loadEnvFile(s.envPath)
	if err != nil {
		return nil, err
	}

	providersChanged := false
	envChanged := false

	if req.Provider != nil {
		cfg := cloneProviderConfig(pf.Providers[name])
		cfg.Name = name
		if err := applyProviderPatch(&cfg, req.Provider); err != nil {
			return nil, validationErr("provider %q: %v", name, err)
		}
		pf.Providers[name] = cfg
		providersChanged = true
	}

	incomingKeys := cleanKeys(req.APIKeys)
	addedKeys := 0
	if len(incomingKeys) > 0 {
		existingKeys := cleanKeys(ef.Keys[name])
		seen := make(map[string]bool, len(existingKeys))
		for _, k := range existingKeys {
			seen[k] = true
		}
		for _, k := range incomingKeys {
			if seen[k] {
				continue
			}
			existingKeys = append(existingKeys, k)
			seen[k] = true
			addedKeys++
		}
		if addedKeys > 0 {
			ef.Keys[name] = existingKeys
			envChanged = true
		}
	}

	if !providersChanged && !envChanged && len(req.APIKeys) == 0 {
		return nil, validationErr("nothing to update for provider %q", name)
	}

	built, warnings, err := BuildRuntimeConfig(pf, ef)
	if err != nil {
		return nil, err
	}

	if err := s.persistAtomic(pf, ef, providersChanged, envChanged); err != nil {
		return nil, err
	}

	return &UpsertResult{
		Name:        name,
		Created:     false,
		AddedKeys:   addedKeys,
		Warnings:    warnings,
		Server:      pf.Server,
		ReloadToken: ef.ReloadToken,
		Providers:   built,
	}, nil
}

// DeleteProviderAndBuild removes a provider from providers.json (and its keys from env.json
// unless keepKeys is true), persists atomically, and rebuilds runtime state.
func (s *ConfigStore) DeleteProviderAndBuild(rawName string, keepKeys bool) (*DeleteResult, error) {
	name, err := normalizeProviderName(rawName)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	pf, err := loadProvidersFile(s.providersPath)
	if err != nil {
		return nil, err
	}
	if _, exists := pf.Providers[name]; !exists {
		return nil, notFoundErr("provider %q not found", name)
	}

	ef, err := loadEnvFile(s.envPath)
	if err != nil {
		return nil, err
	}

	delete(pf.Providers, name)
	deletedKeys := 0
	envChanged := false
	if !keepKeys {
		if keys, ok := ef.Keys[name]; ok {
			deletedKeys = len(keys)
			delete(ef.Keys, name)
			envChanged = true
		}
	}

	built, warnings, err := BuildRuntimeConfig(pf, ef)
	if err != nil {
		return nil, err
	}

	if err := s.persistAtomic(pf, ef, true, envChanged); err != nil {
		return nil, err
	}

	return &DeleteResult{
		Name:        name,
		DeletedKeys: deletedKeys,
		Warnings:    warnings,
		Server:      pf.Server,
		ReloadToken: ef.ReloadToken,
		Providers:   built,
	}, nil
}

// DeleteModelAndBuild removes a single model by id from provider's taskType slice,
// cleaning up empty taskType entries, persists atomically, and rebuilds runtime state.
func (s *ConfigStore) DeleteModelAndBuild(rawName, rawTaskType, rawModelID string) (*UpsertResult, error) {
	name, err := normalizeProviderName(rawName)
	if err != nil {
		return nil, err
	}
	taskType := strings.TrimSpace(rawTaskType)
	if taskType == "" {
		return nil, validationErr("task_type query parameter is required")
	}
	modelID := strings.TrimSpace(rawModelID)
	if modelID == "" {
		return nil, validationErr("id query parameter is required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	pf, err := loadProvidersFile(s.providersPath)
	if err != nil {
		return nil, err
	}
	existingCfg, exists := pf.Providers[name]
	if !exists {
		return nil, notFoundErr("provider %q not found", name)
	}

	specs, ok := existingCfg.Models[taskType]
	if !ok {
		return nil, notFoundErr("model %q not found in provider %q task_type %q", modelID, name, taskType)
	}

	idx := -1
	for i, m := range specs {
		if m.ID == modelID {
			idx = i
			break
		}
	}
	if idx == -1 {
		return nil, notFoundErr("model %q not found in provider %q task_type %q", modelID, name, taskType)
	}

	cfg := cloneProviderConfig(existingCfg)
	cfg.Name = name
	updated := append(cfg.Models[taskType][:idx], cfg.Models[taskType][idx+1:]...)
	if len(updated) == 0 {
		delete(cfg.Models, taskType)
	} else {
		cfg.Models[taskType] = updated
	}
	pf.Providers[name] = cfg

	ef, err := loadEnvFile(s.envPath)
	if err != nil {
		return nil, err
	}

	built, warnings, err := BuildRuntimeConfig(pf, ef)
	if err != nil {
		return nil, err
	}

	if err := s.persistAtomic(pf, ef, true, false); err != nil {
		return nil, err
	}

	return &UpsertResult{
		Name:        name,
		Created:     false,
		AddedKeys:   0,
		Warnings:    warnings,
		Server:      pf.Server,
		ReloadToken: ef.ReloadToken,
		Providers:   built,
	}, nil
}

func (s *ConfigStore) persistAtomic(pf *ProvidersFile, ef *EnvFile, providersChanged, envChanged bool) error {
	var prevProvidersBytes []byte
	prevProvidersExisted := false
	if providersChanged && envChanged {
		if b, readErr := os.ReadFile(s.providersPath); readErr == nil {
			prevProvidersBytes = b
			prevProvidersExisted = true
		}
	}

	if providersChanged {
		if err := writeJSONAtomic(s.providersPath, pf, providersFilePerm); err != nil {
			return fmt.Errorf("failed to write providers config: %w", err)
		}
	}

	if envChanged {
		if err := writeJSONAtomic(s.envPath, ef, envFilePerm); err != nil {
			if providersChanged {
				if prevProvidersExisted {
					_ = os.WriteFile(s.providersPath, prevProvidersBytes, providersFilePerm)
				} else {
					_ = os.Remove(s.providersPath)
				}
			}
			return fmt.Errorf("failed to write env config: %w", err)
		}
	}
	return nil
}

func cloneProviderConfig(src providers.ProviderConfig) providers.ProviderConfig {
	dst := src
	if src.Enabled != nil {
		v := *src.Enabled
		dst.Enabled = &v
	}
	if src.Headers != nil {
		dst.Headers = make(map[string]string, len(src.Headers))
		for k, v := range src.Headers {
			dst.Headers[k] = v
		}
	}
	if src.DefaultParams != nil {
		dst.DefaultParams = make(map[string]interface{}, len(src.DefaultParams))
		for k, v := range src.DefaultParams {
			dst.DefaultParams[k] = v
		}
	}
	if src.ErrorRules != nil {
		dst.ErrorRules = make([]providers.ErrorRule, len(src.ErrorRules))
		for i, r := range src.ErrorRules {
			rc := r
			if r.Keywords != nil {
				rc.Keywords = append([]string(nil), r.Keywords...)
			}
			dst.ErrorRules[i] = rc
		}
	}
	if src.Models != nil {
		dst.Models = make(map[string][]providers.ModelSpec, len(src.Models))
		for taskType, specs := range src.Models {
			cloned := make([]providers.ModelSpec, len(specs))
			for i, m := range specs {
				cloned[i] = cloneModelSpec(m)
			}
			dst.Models[taskType] = cloned
		}
	}
	return dst
}

func cloneModelSpec(m providers.ModelSpec) providers.ModelSpec {
	c := m
	if m.InputModalities != nil {
		c.InputModalities = append([]string(nil), m.InputModalities...)
	}
	if m.OutputModalities != nil {
		c.OutputModalities = append([]string(nil), m.OutputModalities...)
	}
	if m.Tools != nil {
		v := *m.Tools
		c.Tools = &v
	}
	if m.JSONMode != nil {
		v := *m.JSONMode
		c.JSONMode = &v
	}
	return c
}

func applyProviderPatch(cfg *providers.ProviderConfig, patch *ProviderPatch) error {
	if patch.Enabled != nil {
		v := *patch.Enabled
		cfg.Enabled = &v
	}
	if patch.Driver != nil {
		cfg.Driver = strings.TrimSpace(*patch.Driver)
	}
	if patch.Endpoint != nil {
		cfg.Endpoint = strings.TrimSpace(*patch.Endpoint)
	}
	if patch.Auth != nil {
		cfg.Auth = *patch.Auth
	}
	if patch.Headers != nil {
		if cfg.Headers == nil {
			cfg.Headers = make(map[string]string, len(patch.Headers))
		}
		for k, v := range patch.Headers {
			cfg.Headers[k] = v
		}
	}
	if patch.MaxConcurrency != nil {
		cfg.MaxConcurrency = *patch.MaxConcurrency
	}
	if patch.Weight != nil {
		cfg.Weight = *patch.Weight
	}
	if patch.TimeoutSeconds != nil {
		cfg.TimeoutSeconds = *patch.TimeoutSeconds
	}
	if patch.RateLimitSeconds != nil {
		cfg.RateLimitSeconds = *patch.RateLimitSeconds
	}
	if patch.RetryDelaySeconds != nil {
		cfg.RetryDelaySeconds = *patch.RetryDelaySeconds
	}
	if patch.DefaultParams != nil {
		if cfg.DefaultParams == nil {
			cfg.DefaultParams = make(map[string]interface{}, len(patch.DefaultParams))
		}
		for k, v := range patch.DefaultParams {
			cfg.DefaultParams[k] = v
		}
	}
	if patch.ErrorRules != nil {
		rules := make([]providers.ErrorRule, len(patch.ErrorRules))
		for i, r := range patch.ErrorRules {
			rc := r
			if r.Keywords != nil {
				rc.Keywords = append([]string(nil), r.Keywords...)
			}
			rules[i] = rc
		}
		cfg.ErrorRules = rules
	}
	if patch.Models != nil {
		merged, err := mergeModels(cfg.Models, patch.Models)
		if err != nil {
			return err
		}
		cfg.Models = merged
	}
	return nil
}

// mergeModels merges incoming model specs into existing models per task_type by id.
// Existing entries with a matching id are updated in place; new entries are appended.
func mergeModels(existing, incoming map[string][]providers.ModelSpec) (map[string][]providers.ModelSpec, error) {
	out := make(map[string][]providers.ModelSpec, len(existing)+len(incoming))
	for taskType, specs := range existing {
		cloned := make([]providers.ModelSpec, len(specs))
		for i, m := range specs {
			cloned[i] = cloneModelSpec(m)
		}
		out[taskType] = cloned
	}

	for rawTaskType, specs := range incoming {
		taskType := strings.TrimSpace(rawTaskType)
		if taskType == "" {
			return nil, fmt.Errorf("model task_type must not be empty")
		}
		current := out[taskType]
		for _, rawSpec := range specs {
			spec := cloneModelSpec(rawSpec)
			spec.ID = strings.TrimSpace(spec.ID)
			if spec.ID == "" {
				return nil, fmt.Errorf("model in task_type %q must have a non-empty id", taskType)
			}
			replaced := false
			for i := range current {
				if current[i].ID == spec.ID {
					current[i] = spec
					replaced = true
					break
				}
			}
			if !replaced {
				current = append(current, spec)
			}
		}
		out[taskType] = current
	}

	return out, nil
}

// writeJSONAtomic writes v as formatted JSON to a temp file in the target directory, syncs it,
// applies perm, closes it, and atomically renames it onto path.
func writeJSONAtomic(path string, v interface{}, perm os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}

	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')

	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func sortedMapKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
