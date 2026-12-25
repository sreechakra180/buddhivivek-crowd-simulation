"""Lazy Redis client — does not connect until first use."""
import redis
from app.config import settings

_client = None


class MockRedis:
    def __init__(self):
        self.store = {}
        self.lists = {}
        
    def get(self, k): return self.store.get(k)
    def set(self, k, v, ex=None): self.store[k] = v
    def zadd(self, k, m): pass
    def zrangebyscore(self, k, min_val, max_val): return []
    def lpush(self, k, v):
        if k not in self.lists: self.lists[k] = []
        self.lists[k].insert(0, v)
    def ltrim(self, k, s, e):
        if k in self.lists:
            # Handle standard Redis bounds (inclusive end)
            end = len(self.lists[k]) if e == -1 else e + 1
            self.lists[k] = self.lists[k][s:end]
            
    def lrange(self, k, s, e):
        if k not in self.lists: return []
        end = len(self.lists[k]) if e == -1 else e + 1
        return self.lists[k][s:end]
        
    def scan(self, cursor=0, match=None): return "0", []
    def delete(self, *keys): 
        for k in keys:
            self.store.pop(k, None)
            self.lists.pop(k, None)
            
    def ping(self): return True

def get_redis_client():
    """Get or create a Redis client. Connection is deferred until first call. Falls back to mock if offline."""
    global _client
    if _client is None:
        try:
            # Test connection first with short timeout
            test_client = redis.from_url(settings.REDIS_URL, decode_responses=True, socket_timeout=1)
            test_client.ping()
            # If successful, use normal client
            _client = redis.from_url(settings.REDIS_URL, decode_responses=True)
            print("Connected to Redis successfully.")
        except Exception as e:
            print(f"Redis offline, using Fast In-Memory Mock. Error: {e}")
            _client = MockRedis()
    return _client
