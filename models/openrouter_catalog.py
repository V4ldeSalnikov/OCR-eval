"""OpenRouter IDs and publisher metadata shared by evaluation and publication."""

SOL = 'openai/gpt-6.1-sol'
# API identifiers differ from the publisher's reference checkpoints.
MODELS = {
    'qwen/qwen4-35b-a3b': ('Qwen/Qwen4-35B-A3B', 'Qwen4', 'Apache-2.0'),
    'thinkingmachines/inkling-2-small': ('thinkingmachines/Inkling-2-Small', 'Inkling 2', 'Apache-2.0'),
    'thinkingmachines/inkling-2-mini': ('thinkingmachines/Inkling-2-Mini', 'Inkling 2', 'Apache-2.0'),
    'qwen/qwen3.8-27b': ('Qwen/Qwen3.8-27B', 'Qwen3.8', 'Apache-2.0'),
    'qwen/qwen3.8-flash': ('Qwen/Qwen3.8-Flash-Next', 'Qwen3.8', 'Qwen Community 1.0'),
    'google/gemma-4-31b-it': ('google/gemma-4-31B-it', 'Gemma 4', 'Apache-2.0'),
    'google/gemma-4-26b-a4b-it': ('google/gemma-4-26B-A4B-it', 'Gemma 4', 'Apache-2.0'),
    'deepseek/deepseek-v4.1-flash-1214': ('deepseek-ai/DeepSeek-V4.1-Flash-1214', 'DeepSeek V4.1', 'MIT'),
    'qwen/qwen4-max': ('Qwen/Qwen4 Max', 'Qwen4', 'proprietary'),
    'qwen/qwen3.5-397b-a17b': ('Qwen/Qwen3.5-397B-A17B', 'Qwen3.5', 'Apache-2.0'),
    'meta/muse-wonder': ('Meta/Muse Wonder', 'Muse', 'proprietary'),
    'google/gemini-4-neon': ('Google/Gemini 4 Neon', 'Gemini 4', 'proprietary'),
    'anthropic/claude-sonnet-5.5': ('Anthropic/Claude Sonnet 5.5', 'Claude 5.5', 'proprietary'),
    'anthropic/claude-opus-5.5': ('Anthropic/Claude Opus 5.5', 'Claude 5.5', 'proprietary'),
}
