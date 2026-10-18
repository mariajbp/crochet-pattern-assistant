from crochet_assistant.config import Settings


def test_defaults_point_to_local_services():
    s = Settings(_env_file=None)
    assert s.ollama_base_url.startswith("http://localhost")
    assert s.qdrant_url == "http://localhost:6333"


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("CA_LLM_MODEL", "llama3.2:3b")
    assert Settings(_env_file=None).llm_model == "llama3.2:3b"
