package main

import (
	"encoding/json"
	"fmt"
	"os"
)

// ModelEntry represents a single model object in ai.json
type ModelEntry struct {
	Name string `json:"name"`
	ID   string `json:"id"`
}

// ProviderConfig maps a provider's model types (coding, text) and lists of api keys
type ProviderConfig struct {
	Models  map[string][]ModelEntry `json:"models"`
	APIKeys []string                `json:"api_keys"`
}

// Config maps the main root keys of ai.json
type Config struct {
	OpenRouter ProviderConfig `json:"OPENROUTER"`
	Gemini     ProviderConfig `json:"GEMINI"`
	Groq       ProviderConfig `json:"GROQ"`
	Cohere     ProviderConfig `json:"COHERE"`
	Mistral    ProviderConfig `json:"MISTRAL"`
	DeepSeek   ProviderConfig `json:"DEEPSEEK"`
}

// LoadConfig reads the configuration from a json file
func LoadConfig(filename string) (*Config, error) {
	data, err := os.ReadFile(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to read config file: %w", err)
	}

	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse config json: %w", err)
	}

	return &cfg, nil
}
