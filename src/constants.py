import os

# Constants
FAKE_CLASS_GPT_PATH = os.path.join('data', 'fake_words_gpt.txt')
FAKE_CLASS_CUSTOM_PATH = os.path.join('data', 'fake_words_custom.txt')

# Rate Limits per minute
TOKEN_LIMITS = {
    'gpt-4': 20000,
    'gpt-4-32k': 60000,
    # 'gpt-35-allison': 49000,
    'gpt-35-turbo': 49000,
    # 'gpt-35-16k-allison': 240000,
    'gpt-4-vision-preview': 10000,
    'gpt-4-1106-preview': 80000,
    'claude-3-opus-20240229': 25000,
    'claude-3-sonnet-20240229': 25000,
    'claude-2.1': 25000,
    # Non API models
    'lmsys/vicuna-7b-v1.5': None,
    'lmsys/vicuna-13b-v1.5': None,
    'lmsys/vicuna-13b-v1.5-16k': None,
    'liuhaotian/llava-v1.6-vicuna-13b': None,
    'mistralai/Mistral-7B-Instruct-v0.2': None,
}

# (Input, Output) in $
TOKEN_COSTS = {
    'claude-3-opus-20240229': (15, 75),
    'claude-3-sonnet-20240229': (3, 15),
    'claude-2.1': (8, 24)
}

CONTEXT_WINDOW_SIZE = {
    'lmsys/vicuna-7b-v1.5': 4096,
    'lmsys/vicuna-13b-v1.5': 4096,
    'lmsys/vicuna-13b-v1.5-16k': 16000,
    'liuhaotian/llava-v1.6-vicuna-13b': 4096,
    'mistralai/Mistral-7B-Instruct-v0.2': 32000,
}

FAMILY_MAP = {
    'gpt-4': 'gpt',
    'gpt-4-32k':'gpt',
    'gpt-35-turbo': 'gpt',
    'gpt-4-vision-preview': 'gpt',
    'gpt-4-1106-preview': 'gpt',
    'lmsys/vicuna-7b-v1.5': 'llama',
    'lmsys/vicuna-13b-v1.5': 'llama',
    'lmsys/vicuna-13b-v1.5-16k': 'llama',
    'liuhaotian/llava-v1.6-vicuna-13b': 'llama',
    'liuhaotian/llava-1.5-7b': 'llama', # According to https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md, base is Vicuna-1.5
    'claude-3-opus-20240229': 'claude',
    'claude-3-sonnet-20240229': 'claude',
    'claude-2.1': 'claude',
    'mistralai/Mistral-7B-Instruct-v0.2': 'mistral'   
}