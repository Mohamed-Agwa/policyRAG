from app import create_app

QUESTION = {"question": "How many annual leave days can I carry over?"}


def make_app(make_pipeline, settings, limit):
    s = settings.with_overrides(rate_limit=limit, rate_limit_enabled=True)
    app = create_app(pipeline=make_pipeline(use_cache=False), settings=s)
    app.testing = True
    return app.test_client()


def test_chat_is_rate_limited(make_pipeline, settings):
    client = make_app(make_pipeline, settings, "2 per minute")
    assert client.post("/chat", json=QUESTION).status_code == 200
    assert client.post("/chat", json=QUESTION).status_code == 200
    r = client.post("/chat", json=QUESTION)
    assert r.status_code == 429
    assert "Too many questions" in r.get_json()["error"]
    assert "Retry-After" in r.headers


def test_limit_is_per_visitor_ip(make_pipeline, settings):
    # Behind Render's proxy, the visitor's IP arrives in X-Forwarded-For.
    client = make_app(make_pipeline, settings, "1 per minute")
    alice = {"X-Forwarded-For": "203.0.113.10"}
    bob = {"X-Forwarded-For": "203.0.113.20"}
    assert client.post("/chat", json=QUESTION, headers=alice).status_code == 200
    assert client.post("/chat", json=QUESTION, headers=alice).status_code == 429
    assert client.post("/chat", json=QUESTION, headers=bob).status_code == 200


def test_health_and_pages_are_not_limited(make_pipeline, settings):
    client = make_app(make_pipeline, settings, "1 per minute")
    for _ in range(5):
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200


def test_chat_works_with_rate_limiting_disabled(make_pipeline, settings):
    import gc

    s = settings.with_overrides(rate_limit_enabled=False)
    app = create_app(pipeline=make_pipeline(use_cache=False), settings=s)
    app.testing = True
    gc.collect()  # the limiter used to be collected here, breaking /chat
    client = app.test_client()
    for _ in range(3):
        assert client.post("/chat", json=QUESTION).status_code == 200
