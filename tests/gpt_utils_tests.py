import sys

sys.path.insert(0, 'src')
import utils.gpt_utils as gpt_utils

def test_submit_request_multi_tries():
    n_attempts = 1
    model = 'gpt-3.5-turbo'
    message = 'hi'
    sleep_buffer = 21
    # Valid request
    print("Testing valid message...", end='')
    messages = gpt_utils.build_messages([message])
    gpt_utils.submit_request_multi_tries(
            n_attempts=n_attempts,
            sleep_buffer=sleep_buffer,
            messages=messages,
            model=model
        )
    print("success!")
    # Handling invalid requests
    print("Testing invalid message...", end='')
    try:
        gpt_utils.submit_request_multi_tries(
            n_attempts=n_attempts,
            sleep_buffer=sleep_buffer,
            messages=message,
            model=model
        )
        print("failed to catch errors")
    except:
        print("success!")

if __name__ == '__main__':
    test_submit_request_multi_tries()