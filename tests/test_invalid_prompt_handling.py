'''
Test that run_single_sample() catches OpenAI's "invalid_prompt" usage-policy error
and marks the sample as omitted instead of crashing.

No real API calls are made: gpt_utils.submit_request is replaced with a stub that
raises the exact openai.BadRequestError OpenAI returns.

Run from src/:  python test_invalid_prompt_handling.py
'''
import sys
import time
from unittest import mock

import httpx
import openai
import pandas as pd

import gpt_few_shot
from utils import gpt_utils

ERROR_BODY = {
    'error': {
        'message': 'Invalid prompt: your prompt was flagged as potentially violating our usage policy. '
                   'Please try again with a different prompt: '
                   'https://platform.openai.com/docs/guides/reasoning#advice-on-prompting',
        'type': 'invalid_request_error',
        'param': None,
        'code': 'invalid_prompt'}}

SAMPLE_IDX = 7


def make_invalid_prompt_error():
    '''Build the error the same way the openai client does (body = inner "error" dict).'''
    request = httpx.Request('POST', 'https://api.openai.com/v1/chat/completions')
    response = httpx.Response(400, request=request, json=ERROR_BODY)
    return openai.BadRequestError(
        message='Error code: 400 - {}'.format(ERROR_BODY),
        response=response,
        body=ERROR_BODY['error'])


N_CALLS = 0


def raising_submit_request(**kwargs):
    global N_CALLS
    N_CALLS += 1
    raise make_invalid_prompt_error()


def call_run_single_sample():
    test_df = pd.DataFrame({'class_name': ['cat']}, index=[SAMPLE_IDX])
    return gpt_few_shot.run_single_sample(
        test_sample_prompt=['some prompt'],
        message=[{'role': 'user', 'content': 'some prompt'}],
        test_role_list=['user'],
        test_description='a test description',
        sample_idx=SAMPLE_IDX,
        test_df=test_df,
        step_idx=0,
        counter=0,
        n_test=1,
        class_name_column='class_name',
        label_dictionary={'cat': 'cat'},
        class_subset=None,
        gpt_prompt_mode='multi_class',
        gpt_response_type='prediction',
        no_gpt=False,
        gpt_model='gpt-6-luna',
        n_attempts=2,
        openai_client=None,
        temperature=0,
        max_tokens_response=10,
        sleep_buffer=0,
        save_dir=None,
        log_path=None,
        log_frequency=1)


def main():
    # Sanity check: the stub error looks like the real one
    e = make_invalid_prompt_error()
    assert e.code == 'invalid_prompt', e.code
    assert 'violating our usage policy' in str(e), str(e)
    print('[ok] constructed error has code={!r}'.format(e.code))

    # Patch the API call, and skip the 30s retry sleeps
    with mock.patch.object(gpt_utils, 'submit_request', raising_submit_request), \
         mock.patch.object(gpt_utils.time, 'sleep', lambda s: None):
        try:
            result = call_run_single_sample()
        except Exception as err:
            print('[FAIL] run_single_sample raised {}: {}'.format(type(err).__name__, err))
            return 1

    if isinstance(result, BaseException):
        print('[FAIL] run_single_sample returned an exception instead of handling it: {!r}'.format(result))
        return 1

    outputs_dictionary, omit_idxs = result
    if outputs_dictionary is None and omit_idxs == [SAMPLE_IDX]:
        print('[ok] usage-policy error caught; sample {} omitted'.format(SAMPLE_IDX))
        if N_CALLS != 1:
            print('[FAIL] request was attempted {} times; expected 1 (no retry on 400)'.format(N_CALLS))
            return 1
        print('[PASS] request attempted once (no retry on 400)')
        return 0
    print('[FAIL] unexpected result: outputs={!r}, omit_idxs={!r}'.format(outputs_dictionary, omit_idxs))
    return 1


if __name__ == '__main__':
    sys.exit(main())
