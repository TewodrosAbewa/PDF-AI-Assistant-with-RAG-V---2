import time

def safe_llm_call(func, *args, retries=3, wait=40, **kwargs):
    for attempt in range(retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                if attempt < retries - 1:
                    time.sleep(wait)
                else:
                    raise e
            else:
                raise e