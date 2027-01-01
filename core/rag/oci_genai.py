"""
oci_genai.py — Cliente para consumir modelos de OCI Generative AI (Cohere Command A).

Lee la configuración de OCI_CONFIG_DIR (config + key.pem + .env) y expone
una clase OCIGenAI con un método .chat() compatible en espíritu con ChatOllama.invoke().

Modelo por defecto: cohere.command-a-03-2025 (MODEL_GEN_AI del .env), región sa-saopaulo-1.

Uso:
    from oci_genai import OCIGenAI
    llm = OCIGenAI()
    print(llm.chat("Explica en una frase qué es la Ley 32069."))
"""
import configparser
import json
import os
from pathlib import Path
import oci

CFG_DIR = os.environ.get("OCI_CONFIG_DIR", str(Path(__file__).resolve().parent.parent.parent / "oci" / "config"))


def _load_oci_config(cfg_dir, profile="DEFAULT"):
    """Lee el config de OCI sin el validador de from_file (que rechaza la ruta
    relativa key_file=config/key.pem) y fija key_file a ruta absoluta."""
    cp = configparser.ConfigParser()
    cp.read(os.path.join(cfg_dir, "config"))
    config = dict(cp[profile])
    config["key_file"] = os.path.join(cfg_dir, "key.pem")
    oci.config.validate_config(config)
    return config


def _load_env(path):
    """Parser mínimo de .env (KEY="valor" / KEY=valor), ignora comentarios."""
    env = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


class OCIGenAI:
    def __init__(self, cfg_dir=CFG_DIR, model_id=None, temperature=0):
        env = _load_env(os.path.join(cfg_dir, ".env"))
        config = _load_oci_config(cfg_dir, "DEFAULT")
        self.compartment_id = env["COMPARTMENT_ID"]
        self.model_id = model_id or env["MODEL_GEN_AI"]
        self.endpoint = env["SERVICE_ENDPOINT"]
        self.temperature = temperature
        self.client = oci.generative_ai_inference.GenerativeAiInferenceClient(
            config, service_endpoint=self.endpoint,
            retry_strategy=oci.retry.NoneRetryStrategy(), timeout=(10, 240))

    def chat(self, message, max_tokens=600, temperature=None, preamble=None):
        m = oci.generative_ai_inference.models
        req = m.CohereChatRequest(
            message=message,
            max_tokens=max_tokens,
            temperature=self.temperature if temperature is None else temperature,
            is_stream=False,
        )
        if preamble:
            req.preamble_override = preamble
        detail = m.ChatDetails(
            compartment_id=self.compartment_id,
            serving_mode=m.OnDemandServingMode(model_id=self.model_id),
            chat_request=req,
        )
        resp = self.client.chat(detail)
        return resp.data.chat_response.text

    def chat_stream(self, message, max_tokens=800, temperature=None, preamble=None):
        """Generador que emite los fragmentos de texto conforme Command A los produce
        (is_stream=True). Cada evento Cohere trae el delta en el campo 'text'; el evento
        final trae 'finishReason'."""
        m = oci.generative_ai_inference.models
        req = m.CohereChatRequest(
            message=message,
            max_tokens=max_tokens,
            temperature=self.temperature if temperature is None else temperature,
            is_stream=True,
        )
        if preamble:
            req.preamble_override = preamble
        detail = m.ChatDetails(
            compartment_id=self.compartment_id,
            serving_mode=m.OnDemandServingMode(model_id=self.model_id),
            chat_request=req,
        )
        resp = self.client.chat(detail)
        for event in resp.data.events():
            try:
                d = json.loads(event.data)
            except (ValueError, TypeError):
                continue
            if d.get("finishReason"):
                break
            txt = d.get("text")
            if txt:
                yield txt


if __name__ == "__main__":
    import time
    llm = OCIGenAI()
    print(f"Modelo: ...{llm.model_id[-12:]}  región/endpoint: {llm.endpoint}")
    t = time.perf_counter()
    out = llm.chat("Responde en una sola frase: ¿qué regula la Ley N° 32069 del Perú?")
    print(f"\n🤖 {out}\n⏱️ {time.perf_counter()-t:.1f}s")
