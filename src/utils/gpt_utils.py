# import openai
import base64
import numpy as np
from openai import OpenAI, AzureOpenAI
import os

from scipy.spatial.distance import cosine
import sys
import time
import tiktoken

sys.path.insert(0, 'src')
from utils import utils, data_utils

# openai.organization = os.environ['OPENAI_ORG_KEY']
# openai.api_key = os.environ['OPENAI_API_KEY']
START_TOKEN = '<|im_start|>'
STOP_TOKEN = '<|im_end|>'
AVAILABLE_REGIONS = ['us-east', 'australia-east', 'us-west']

def authenticate(azure=True,
                 region='us-east'):
    assert region in AVAILABLE_REGIONS
    if azure:
        api_key_path = os.path.expanduser(os.path.join("~/.ssh", "openai-azure-{}".format(region)))
        api_base_path = os.path.expanduser(os.path.join("~/.ssh", "openai-azure-base-{}".format(region)))
        api_base = open(api_base_path).read().strip()
        api_key = open(api_key_path).read().strip()
        api_version = "2023-03-15-preview"
        client = AzureOpenAI(
            azure_endpoint=api_base,
            api_key=api_key,
            api_version=api_version
        )
        # openai.api_type = 'azure'
        # openai.api_base = open(api_base_path).read().strip()
        # openai.api_version = "2023-03-15-preview"
        # openai.api_key = open(api_key_path).read().strip()
    else:
        client = OpenAI(
            organization=os.environ['OPENAI_ORG_KEY'],
            api_key=os.environ['OPENAI_API_KEY']
        )
        # openai.organization = os.environ['OPENAI_ORG_KEY']
        # openai.api_key = os.environ['OPENAI_API_KEY']
    return client

def get_token_length(string,
                     model,
                     ):
    '''
    Given a string (or list of strings) and which model will be requested, return length of tokenized string
    
    Arg(s):
        string : str or list[str]
        model : str
            name of model
    
    Returns:
        int : length of tokenized string(s)
    '''
    encoding = tiktoken.encoding_for_model(model)
    
    if type(string) == list:
        token_lengths = 0
        for cur_string in string:
            cur_tokens = encoding.encode(cur_string)
            token_lengths += len(cur_tokens)
        return token_lengths        
    else: 
        tokens = encoding.encode(str(string))
        
        return len(tokens)
            
            
def count_prompts_tokens(contents,
                          model):
    '''
    Given list of strings, calculate number of tokens for all strings

    Arg(s):
        contents : list[str]
            list of strings of messages

    Returns: 
        int : number of tokens
    '''       

    n_tokens = 0
    for content in contents:
        n_tokens += get_token_length(content, model=model)

    return n_tokens

def count_messages_token(message,
                         model, 
                        #  base64_encoding_cache,
                         high_image_res):
    '''
    Given messages (payload format), count the number of tokens

    Arg(s):
        message : list[dict]
        model : str
        high_image_res : bool

    Returns:
        n_tokens : int
    '''
    n_tokens = 0
    for message_element in message:
        content = message_element['content']
        # If content is string, count tokens
        if type(content) == str:
            n_tokens += get_token_length(
                string=content,
                model=model
            )
        else: # content = list[JSON objects]
            for content_element in content:
                if content_element['type'] == 'text':
                    n_tokens += get_token_length(
                        string=content_element['text'],
                        model=model
                    )
                elif content_element['type'] == 'image_url':
                    # Count maximum number of tokens possible according to https://platform.openai.com/docs/guides/vision
                    if high_image_res:
                        n_tokens += 129
                    else:
                        n_tokens += 65
    return n_tokens

def build_messages(strings,
                   gpt_model,
                   roles=None,
                   ):
    '''
    Given a list of strings, build up message request array
    
    Arg(s):
        strings : list[str]
            list of messages to send
        gpt_model : str
            type of GPT model to use, determines formatting of messages
        roles : list[str] or None
            role for each message, default is 'user'
            
    Returns:
        messages : list[dict]
            list of messages in correct format for GPT
    '''
    if 'instruct' in gpt_model:
        messages = START_TOKEN
        for string in strings:
            messages += string
        messages += STOP_TOKEN
    else:
        if roles is None:
            roles = ['user' for _ in strings]
        assert len(strings) == len(roles)
        messages = []
        for string, role in zip(strings, roles):
            messages.append({
                'role': role,
                'content': string
            })
        
    return messages

def build_messages_4v(contents,
                    #   gpt_model,
                      roles,
                      high_image_res,
                      encoding_cache):
    '''
    Build messages for GPT-4V, inserting base64 images in place of image names
    '''
    assert len(contents) == len(roles), "Received {} elements for content but {} roles".format(
        len(content), len(roles)
    )
    detail = "high" if high_image_res else "low"
    messages = []
    # Iterate through contents and roles
    for content, role in zip(contents, roles):
        # If the content is string, append message to list
        if type(content) == str:
            messages.append({
                'role': role,
                'content': content
            })
        # Otherwise if it is a list, obtain encodings for images in list
        elif type(content) == list:
            message = []
            for element in content:
                if element in encoding_cache:  # it is an image
                    message.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encoding_cache[element]}",
                            "detail": detail
                        }
                    })
                else:
                    message.append({
                        "type": "text",
                        "text": element
                    })

            messages.append({
                "role": role,
                "content": message
            })

    assert len(messages) == len(contents)
    return messages

def submit_request(messages,
                   client,
                   model,
                #    azure=True,
                   temperature=0,
                   top_p=1,
                   n_choices=1,
                #    log_probs=False,
                #    top_logprobs=None,
                   presence_penalty=0,
                   frequency_penalty=0,
                   max_tokens=None):
    '''
    Given model, message, and other GPT parameters, submit a GPT request and return response object
    
    Arg(s):
        messages : list[dict]
            list of dictionary items (like created by build_messages())
        client : 
            Return of authenticate()
        model : str
            type of model to use
        temperature : float
        top_p : float
        n_choices : int
            GPT API parameter n
        presence_penalty : float
        frequency_penalty: float
    '''
    # if 'gpt-35' in model:
    #     log_probs = None

    # if log_probs and top_logprobs is None:
    #     top_logprobs = 5
    # elif not log_probs and top_logprobs is not None:
    #     top_logprobs = None

    # if azure:
    if 'instruct' in model:
        response = client.chat.completions.create(
            model=model,
            prompt=messages,  # this keyword is different (not verified after package update)
            temperature=temperature,
            top_p=top_p,
            n=n_choices,
            # logprobs=log_probs,
            # top_logprobs=top_logprobs,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            max_tokens=max_tokens)
    else:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            n=n_choices,
            # logprobs=log_probs,
            # top_logprobs=top_logprobs,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            max_tokens=max_tokens)
    # else:
    #     response = client.chat.completions.create(
    #         model=model,
    #         messages=messages,
    #         temperature=temperature,
    #         top_p=top_p,
    #         n=n_choices,
    #         presence_penalty=presence_penalty,
    #         frequency_penalty=frequency_penalty)
    
    return response

def submit_request_multi_tries(n_attempts,
                               messages,
                               client,
                               model,
                            #    azure=True,
                               temperature=0,
                               top_p=1,
                               n_choices=1,
                            #    log_probs=False,
                            #    top_logprobs=None,
                               presence_penalty=0,
                               frequency_penalty=0,
                               max_tokens=None,
                               retry_timeout=30,
                               log_path=None):
    '''
    Try to submit request. If fails, wait retry_timeout before trying again. Makes at most n_attempts.

    Arg(s):
        n_attempts : int
        messages : list[dict]
        client : openai.lib.azure.AzureOpenAI
        model : str
        azure : bool
    '''
    
    successful_request = False
    attempt_ctr = 0
    exception = None
    while not successful_request and attempt_ctr < n_attempts:
        attempt_ctr += 1
        try:
            response = submit_request(
                messages=messages,
                model=model,
                client=client,
                # azure=azure,
                temperature=temperature,
                top_p=top_p,
                n_choices=n_choices,
                # log_probs=log_probs,
                # top_logprobs=top_logprobs,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                max_tokens=max_tokens)
            successful_request = True
            return response
        except Exception as e:
            utils.informal_log(e, log_path)
            exception = e
            time.sleep(retry_timeout)
    if not successful_request:
        raise ValueError("Aborting. {} failed GPT request attempts. Most recent error: '{}'".format(
            n_attempts, exception))
    

    
def get_response_strings(response,
                         gpt_model):
    '''
    Given response object from GPT API, return content of each response choice
    
    Arg(s):
        response : dict
            Returned response object from GPT
        
    Returns:
        response_strings: list[str]
            list of response strings
    '''
    response_strings = []

    for choice in response.choices:
        if 'instruct' in gpt_model:
            response_strings.append(choice['text'])  # not updated after package update
        else:
            response_strings.append(choice.message.content)
        
    return response_strings
                   
def get_embedding(string,
                  client,
                  embedding_model):
    '''
    Given string and model, return the embedding of the string
    
    Arg(s):
        string : str or list[str]
            string we want to embed
        client :
            Return of authenticate()
        embedding_model : str
            Name of model deployment

    Returns:
        embeddings : np.array or list[np.array]
    '''

    response = client.embeddings.create(
        input=string,
        model=embedding_model,
        encoding_format='float'
    )
    embeddings = []
    for item in response.data:
        embeddings.append(np.array(item.embedding))
    if type(string) == str:
        return embeddings[0]
    else:
        return embeddings
    # return response.data[0].embedding

def encode_image(image_path):
    '''
    From https://platform.openai.com/docs/guides/vision
    '''
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def manually_add_output(outputs_pickle_path,
                        test_csv_path,  # test_split csv path
                        idxs,  # sample idxs of samples to manually patch
                        text_column='tags',
                        prediction='content_filtered',
                        debug=True):
    '''
    Manually add predictions for specified idxs, most likely due to unexplainable content filtering
    '''
    outputs = utils.read_file(outputs_pickle_path)
    test_df = utils.read_file(test_csv_path)

    class_name_column = data_utils.get_class_name_column(outputs_pickle_path)

    utils.informal_log("Outputs has {} entries".format(len(outputs)))
    utils.informal_log("Example: ")
    key_ex = list(outputs.keys())[0]
    val_ex = list(outputs.values())[0]
    utils.informal_log("{}: {}".format(key_ex, val_ex))
    for idx in idxs:
        data = test_df[test_df['index'] == idx][text_column].item()
        label = test_df[test_df['index'] == idx][class_name_column].item()

        if (idx, data) in outputs:
            print("{} {} in outputs".format(idx, data))
        else:
            outputs[(idx, data)] = {
                'idx': idx,
                'label': label,
                'prediction': prediction
            }
    utils.informal_log("Outputs has {} entries".format(len(outputs)))

    if not debug:
        utils.write_file(outputs, outputs_pickle_path, overwrite=True)


