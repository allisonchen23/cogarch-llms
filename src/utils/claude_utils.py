import anthropic
import os, sys
import time

sys.path.insert(0, 'src')
from utils import utils
from constants import TOKEN_COSTS

def authenticate():
    api_key_path = os.path.expanduser(os.path.join("~/.ssh", "anthropic-allison-org"))
    api_key = open(api_key_path).read().strip()

    client = anthropic.Anthropic(
        api_key=api_key)
    return client

def build_messages(strings,
                   roles,
                   use_images=False,
                   encoding_cache=None):
    '''
    Given list of strings and roles, return messages between user and assistant as an object then return system prompt separately
    '''
    if not use_images:
        system_prompt = None
        messages = []
        for string, role in zip(strings, roles):
            if role == 'system':
                assert system_prompt is None, "Received 2 system prompts"
                system_prompt = string
            else:
                messages.append({
                    "role": role,
                    "content": string
                })
    else:
        assert encoding_cache is not None, "Cannot use images without encoding_cache"
        system_prompt = None
        messages = []
        for content, role in zip(strings, roles):
            if role == 'system':
                assert system_prompt is None, "Received 2 system prompts"
                system_prompt = content
            else:
                if type(content) == str:
                    messages.append({
                        "role": role,
                        "content": content
                    })
                elif type(content) == list:
                    message = []
                    for element in content:
                        if element in encoding_cache: # it is an image
                            message.append({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": encoding_cache[element]
                                }
                            })
                        else:  # it is text
                            message.append({
                                "type": "text",
                                "text": element
                            })
                    messages.append({
                        "role": role,
                        "content": message
                    })
    assert len(messages) == len(strings) - 1 # subtract 1 because system prompt
    
    return messages, system_prompt

def submit_request(messages,
                   system_prompt,
                   model,
                   client,
                   temperature,
                   max_tokens):
    '''
    Given a message and system prompt, submit request to Claude and return response
    '''
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=messages,
        temperature=temperature)
    
    return response

def submit_request_multi_tries(n_attempts,
                               messages,
                               system_prompt,
                               model,
                               client,
                               temperature=0,
                               max_tokens=250,
                               retry_timeout=30,
                               log_path=None):
    successful_request = False
    attempt_ctr = 0
    exception = None
    while not successful_request and attempt_ctr < n_attempts:
        attempt_ctr += 1
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=messages,
                temperature=temperature)
            successful_request = True
            return response
        except Exception as e:
            utils.informal_log("Attempt {}/{} failed. Error: {}".format(attempt_ctr, n_attempts, e))
            time.sleep(retry_timeout)
            exception = e
    
    if not successful_request:
        raise ValueError("Aborting. {} failed Claude request attempts. Most recent error: '{}'".format(
            n_attempts, exception))

def extract_response(response):
    '''
    Given response object, extract the text response
    '''

    return response.content[0].text

def count_tokens(response):
    '''
    Given response object, return number of tokens (input + output)
    '''

    return response.usage.input_tokens + response.usage.output_tokens

def get_cost(response,
             return_breakdown=False):
    '''
    Given the response, calculate the cost of the request

    Returns:
        (input_cost, output_cost)
    '''

    input_cost = response.usage.input_tokens * TOKEN_COSTS[response.model][0] / 1e6
    output_cost = response.usage.output_tokens * TOKEN_COSTS[response.model][1] / 1e6
    total = input_cost + output_cost
    
    if not return_breakdown:
        return total
    else:
        return total, input_cost, output_cost
