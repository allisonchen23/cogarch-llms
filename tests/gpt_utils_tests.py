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

def test_azure_auth():
    azure = True
    gpt_utils.authenticate(azure)

    messages = gpt_utils.build_messages(['this is a test'])
    model = 'gpt-35-allison'
    responses = []
    for i in range(5):
        responses.append(gpt_utils.submit_request_multi_tries(
            n_attempts=1,
            sleep_buffer=1,
            messages=messages,
            model=model,
            azure=azure
        ))
    print(responses)

if __name__ == '__main__':
    # test_submit_request_multi_tries()
    test_azure_auth()