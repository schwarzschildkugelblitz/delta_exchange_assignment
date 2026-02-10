import functools

OPERATOR_REGISTRY = {}

def register(category):
    """
    Decorator to register operators for the DSL.
    """
    def decorator(func):
        name = func.__name__
        
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        
        OPERATOR_REGISTRY[name] = wrapper
        return wrapper
    return decorator