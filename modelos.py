# Base atualizada dos modelos de IA usados pelo app.
#
# Fontes consultadas em 2026-12-02:
# - OpenAI API docs: https://developers.openai.com/api/docs/pricing
# - Google Gemini API docs: https://aistudio.google.com/docs/models
# - Anthropic Claude Platform docs: https://platform.claude.com/docs/en/models/overview
# - Groq supported models: https://console.groq.com/docs/models
# - OpenRouter public models API: https://openrouter.ai/api/v1/models
# - X.AI models API: https://docs.grok.com/developers/pricing
# - DeepSeek models API: https://api-docs.deepseek.com/quick_start/pricing/

from datetime import datetime, timezone

import pandas as pd


DATA_ATUALIZACAO = "2026-12-02"

OPENAI_BASE_URL = "https://api.openai.com/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
XAI_BASE_URL = "https://api.x.ai/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"


def _modelo(
    *,
    empresa,
    modelo_id,
    modelo_nome,
    provedor,
    base_url,
    api_tipo,
    api_key_secret,
    custo_input_1M,
    custo_output_1M,
    tier,
    creditos,
    contexto_tokens,
    status,
    fonte,
    logo,
    cor,
    observacao="",
    selecionar_padrao=False,
):
    return {
        "uid": f"{provedor}::{modelo_id}",
        "empresa": empresa,
        "modelo_id": modelo_id,
        "modelo_nome": modelo_nome,
        "provedor": provedor,
        "base_url": base_url,
        "api_tipo": api_tipo,
        "api_key_secret": api_key_secret,
        "custo_input_1M": custo_input_1M,
        "custo_output_1M": custo_output_1M,
        "tier": tier,
        "creditos": creditos,
        "contexto_tokens": contexto_tokens,
        "status": status,
        "fonte": fonte,
        "logo": logo,
        "cor": cor,
        "observacao": observacao,
        "selecionar_padrao": selecionar_padrao,
    }


# Rotas das APIs diretas. Nunca troque uma chave junto com o ID do modelo.
_ROTAS = {
    "OpenAI": (OPENAI_BASE_URL, "openai_responses", "OPENAI_API_KEY", "OpenAI API docs"),
    "Google Gemini": (GEMINI_OPENAI_BASE_URL, "chat_completions", "GEMINI_API_KEY", "Gemini API docs"),
    "Anthropic": ("", "anthropic_messages", "ANTHROPIC_API_KEY", "Claude API docs"),
    "Groq": (GROQ_BASE_URL, "chat_completions", "GROQ_API_KEY", "Groq supported models"),
    "X.AI": (XAI_BASE_URL, "chat_completions", "XAI_API_KEY", "xAI pricing docs"),
    "DeepSeek": (DEEPSEEK_BASE_URL, "chat_completions", "DEEPSEEK_API_KEY", "DeepSeek pricing docs"),
}


def _direto(provedor, empresa, id_modelo, nome, entrada, saida, contexto, tier, creditos,
            observacao, *, status="Atual", padrao=False):
    base, tipo, chave, fonte = _ROTAS[provedor]
    return _modelo(
        empresa=empresa, modelo_id=id_modelo, modelo_nome=nome, provedor=provedor,
        base_url=base, api_tipo=tipo, api_key_secret=chave,
        custo_input_1M=f"${entrada:.2f}", custo_output_1M=f"${saida:.2f}",
        contexto_tokens=contexto, tier=tier, creditos=creditos, status=status,
        fonte=fonte, logo=_logo_da_empresa(empresa),
        cor={"OpenAI":"#1f77b4", "Google Gemini":"#4285f4", "Anthropic":"#d97757",
             "Groq":"#f55036", "X.AI":"#1a1a1a", "DeepSeek":"#4d6bfe"}[provedor],
        observacao=observacao, selecionar_padrao=padrao,
    )


def _catalogo_direto():
    return [
        _direto("OpenAI", "OpenAI", "gpt-6.2-astra", "GPT-6.2 Astra", 8, 40,
                1_050_000, "Elite", 10, "Raciocínio avançado. Acima de 272 mil tokens: US$ 16 / US$ 60 por milhão."),
        _direto("OpenAI", "OpenAI", "gpt-6.2-sol", "GPT-6.2 Sol", 2, 10,
                1_050_000, "Pro", 5, "Acima de 272 mil tokens: US$ 4 / US$ 15 por milhão."),
        _direto("OpenAI", "OpenAI", "gpt-6-luna", "GPT-6 Luna", .10, .50,
                1_050_000, "Básico", 2, "Acima de 272 mil tokens de entrada: US$ 0,20 / US$ 0,75 por milhão.", padrao=True),
        _direto("Google Gemini", "Google", "gemini-4-carbon", "Gemini 4 Carbon", 4, 20,
                1_048_576, "Elite", 5, "Modelo multimodal de ponta. Camada paga."),
        _direto("Google Gemini", "Google", "gemini-4-neon", "Gemini 4 Neon", 3, 15,
                1_048_576, "Pro", 4, "Modelo multimodal de baixa latência. Camada paga."),
        _direto("Google Gemini", "Google", "gemini-4-hydrogen", "Gemini 4 Hydrogen", 1.50, 7.50,
                1_048_576, "Pro", 2, "Multimodal para uso geral. Compatível com Chat Completions."),
        _direto("Google Gemini", "Google", "gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", .30, 2.50,
                1_048_576, "Básico", 1, "Modelo econômico. O limite indicado é de entrada.", padrao=True),
        _direto("Anthropic", "Anthropic", "claude-fable-5-2", "Claude Fable 5.2", 8, 40,
                1_000_000, "Elite", 10, "Raciocínio complexo e tarefas longas."),
        _direto("Anthropic", "Anthropic", "claude-opus-5-5", "Claude Opus 5.5", 4, 20,
                1_000_000, "Elite", 5, "Modelo avançado para código e análise."),
        _direto("Anthropic", "Anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", 2, 10,
                1_000_000, "Pro", 2, "Equilíbrio entre velocidade e capacidade.", padrao=True),
        _direto("Anthropic", "Anthropic", "claude-haiku-5-5", "Claude Haiku 5.5", .10, .50,
                1_000_000, "Básico", 1, "Até 100 mil tokens de entrada. Acima: US$ 0,50 / US$ 2,50 por milhão."),
        _direto("Groq", "OpenAI", "openai/gpt-oss-120b", "GPT-OSS 120B", .33, .71,
                131_072, "Básico", 1, "Modelo aberto de raciocínio, servido pela Groq.", padrao=True),
        _direto("Groq", "OpenAI", "openai/gpt-oss-20b", "GPT-OSS 20B", .17, .36,
                131_072, "Básico", 1, "Alternativa aberta mais econômica na Groq."),
        _direto("Groq", "Qwen", "qwen/qwen3.8-27b", "Qwen 3.8 27B", .80, 4,
                131_072, "Preview", 2, "Multimodal e com raciocínio configurável.", status="Preview"),
        _direto("X.AI", "xAI", "grok-4.7", "Grok 4.7", 2, 6,
                500_000, "Elite", 10, "A partir de 200 mil tokens de entrada: US$ 4 / US$ 12 por milhão.", padrao=True),
        _direto("X.AI", "xAI", "grok-4.3", "Grok 4.3", 1.25, 2.50,
                1_000_000, "Pro", 4, "A partir de 200 mil tokens de entrada: US$ 2,50 / US$ 5 por milhão."),
        _direto("DeepSeek", "DeepSeek", "deepseek-flash", "DeepSeek V4.1 Flash", .30, 1.20,
                1_000_000, "Básico", 1, "Pico sem cache. Fora do pico: US$ 0,15 / US$ 0,60 por milhão.", padrao=True),
        _direto("DeepSeek", "DeepSeek", "deepseek-v4-pro", "DeepSeek V4 Pro", 1.32, 3.96,
                1_000_000, "Pro", 2, "Pico sem cache. Fora do pico: US$ 0,66 / US$ 1,98 por milhão."),
    ]


# ---------------------------------------------------------------------------
# OpenRouter Free: lista dinâmica com fallback.
# ---------------------------------------------------------------------------

# Ordem de preferência para o que já vem marcado no Laboratório. Só entram os
# que estiverem realmente vivos no momento do carregamento.
OPENROUTER_PREFERIDOS = (
    # O roteador vem primeiro: ele sorteia entre os gratuitos que estão de pé,
    # então é o que menos esbarra no rate limit compartilhado do free tier.
    "openrouter/free",
    "z-ai/glm-5.2:free",
    "poolside/laguna-s-2.1:free",
    "openai/gpt-oss-20b:free",
)
OPENROUTER_MAX_PADRAO = 4

# Snapshot verificado em 2026-08-18 contra /api/v1/models.
# (empresa, modelo_id, nome, contexto, expira_em, criado_em)
OPENROUTER_FREE_SNAPSHOT = [
    ("OpenRouter", "openrouter/free", "Free Models Router", 200_000, "", ""),
    ("Dots Studio", "dots-studio/dots-3-note-preview:free", "Dots3-Note Preview", 512_000, "", "2026-08-14"),
    ("LiquidAI", "liquid/lfm-2.5-2.6b:free", "LFM2.5-2.6B", 128_000, "", "2026-08-11"),
    ("NVIDIA", "nvidia/nemotron-3.5-lightning:free", "Nemotron 3.5 Lightning", 1_000_000, "", "2026-08-11"),
    ("Poolside", "poolside/laguna-s-2.1:free", "Laguna S 2.1", 262_144, "", "2026-07-21"),
    ("Poolside", "poolside/laguna-xs-2.1:free", "Laguna XS 2.1", 262_144, "", "2026-06-25"),
    ("Cohere", "cohere/north-mini-code:free", "North Mini Code", 256_000, "", "2026-06-17"),
    ("Z.ai", "z-ai/glm-5.2:free", "GLM 5.2", 256_000, "", "2026-06-16"),
    ("NVIDIA", "nvidia/nemotron-3.5-content-safety:free", "Nemotron 3.5 Content Safety", 128_000, "", "2026-06-04"),
    ("NVIDIA", "nvidia/nemotron-3-ultra-550b-a55b:free", "Nemotron 3 Ultra", 1_000_000, "", "2026-06-04"),
    ("NVIDIA", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "Nemotron 3 Nano Omni", 256_000, "", "2026-04-28"),
    ("Google", "google/gemma-4-26b-a4b-it:free", "Gemma 4 26B A4B", 262_144, "", "2026-04-03"),
    ("Google", "google/gemma-4-31b-it:free", "Gemma 4 31B", 262_144, "", "2026-04-02"),
    ("NVIDIA", "nvidia/nemotron-3-super-120b-a12b:free", "Nemotron 3 Super", 262_144, "", "2026-03-11"),
    ("NVIDIA", "nvidia/nemotron-3-nano-30b-a3b:free", "Nemotron 3 Nano 30B A3B", 256_000, "", "2025-12-14"),
    ("NVIDIA", "nvidia/nemotron-nano-12b-v2-vl:free", "Nemotron Nano 12B 2 VL", 128_000, "2026-08-24", "2025-10-28"),
    ("NVIDIA", "nvidia/nemotron-nano-9b-v2:free", "Nemotron Nano 9B V2", 128_000, "", "2025-09-05"),
    ("OpenAI", "openai/gpt-oss-20b:free", "gpt-oss-20b", 131_072, "", "2025-08-05"),
]

# Os logos são por empresa e nem toda empresa do OpenRouter tem um arquivo.
LOGOS_POR_EMPRESA = {
    "anthropic": "anthropic.JPG",
    "deepseek": "deepseek.JPG",
    "google": "google.JPG",
    "meta": "meta.JPG",
    "meta-llama": "meta.JPG",
    "mistral": "mistral.JPG",
    "mistralai": "mistral.JPG",
    "moonshotai": "moonshot.jpg",
    "openai": "openai.jpg",
    "qwen": "qwen.JPG",
    "x.ai": "xai.JPG",
    "xai": "xai.JPG",
    "z.ai": "zai.JPG",
}


def _logo_da_empresa(empresa):
    return LOGOS_POR_EMPRESA.get(str(empresa).strip().lower(), "openrouter.JPG")


def _observacao_openrouter(criado, expira, indices=None):
    partes = []
    if criado:
        partes.append(f"Criado no OpenRouter em {criado}.")
    if expira:
        partes.append(f"Expira em {expira}.")
    if indices:
        rotulos = [
            ("Inteligência", indices.get("indice_inteligencia")),
            ("Código", indices.get("indice_codigo")),
            ("Agêntico", indices.get("indice_agentico")),
        ]
        marcados = [f"{rotulo} {valor:g}" for rotulo, valor in rotulos if valor is not None]
        if marcados:
            partes.append("Artificial Analysis: " + ", ".join(marcados) + ".")
    return " ".join(partes)


def _modelo_openrouter(
    *, empresa, modelo_id, nome, contexto, observacao, custo_input="$0.00", custo_output="$0.00"
):
    return _modelo(
        empresa=empresa,
        modelo_id=modelo_id,
        modelo_nome=nome,
        provedor="OpenRouter Free",
        base_url=OPENROUTER_BASE_URL,
        api_tipo="chat_completions",
        api_key_secret="OPENROUTER_API_KEY",
        custo_input_1M=custo_input,
        custo_output_1M=custo_output,
        tier="Free",
        creditos=0,
        contexto_tokens=contexto,
        status="Free",
        fonte="OpenRouter public models API",
        logo=_logo_da_empresa(empresa),
        cor="#e74c3c",
        observacao=observacao,
    )


def _marcar_padroes(modelos):
    """Pré-seleciona os preferidos que existirem na lista carregada."""
    disponiveis = {modelo["modelo_id"] for modelo in modelos}
    padroes = [
        modelo_id for modelo_id in OPENROUTER_PREFERIDOS if modelo_id in disponiveis
    ][:OPENROUTER_MAX_PADRAO]
    if not padroes and modelos:
        padroes = [modelos[0]["modelo_id"]]
    for modelo in modelos:
        modelo["selecionar_padrao"] = modelo["modelo_id"] in padroes
    return modelos


def _carregar_openrouter_free():
    """Monta a fatia OpenRouter do catálogo, ao vivo quando possível."""
    try:
        from openrouter_api import listar_modelos, modelos_gratuitos, normalizar

        resultado = listar_modelos()
        brutos = modelos_gratuitos(resultado.get("modelos") or [])
    except Exception as exc:  # rede, import, JSON malformado: cai no snapshot.
        resultado = {"origem": "indisponivel", "erro": f"{exc.__class__.__name__}: {exc}"}
        brutos = []

    if not brutos:
        modelos = [
            _modelo_openrouter(
                empresa=empresa,
                modelo_id=modelo_id,
                nome=nome,
                contexto=contexto,
                observacao=_observacao_openrouter(criado, expira),
            )
            for empresa, modelo_id, nome, contexto, expira, criado in OPENROUTER_FREE_SNAPSHOT
            if not expira or expira >= datetime.now(timezone.utc).date().isoformat()
        ]
        status = {
            "origem": "snapshot",
            "erro": resultado.get("erro", ""),
            "buscado_em": 0.0,
            "total": len(modelos),
        }
        return _marcar_padroes(modelos), status

    modelos = []
    for bruto in brutos:
        dados = normalizar(bruto)
        modelos.append(
            _modelo_openrouter(
                empresa=dados["autor"],
                modelo_id=dados["id"],
                nome=dados["nome"],
                contexto=dados["contexto_tokens"],
                custo_input=dados["custo_input_1M"],
                custo_output=dados["custo_output_1M"],
                observacao=_observacao_openrouter(
                    dados["criado_em"], dados["expira_em"], dados
                ),
            )
        )

    _marcar_padroes(modelos)

    status = {
        "origem": resultado.get("origem", "api"),
        "erro": resultado.get("erro", ""),
        "buscado_em": resultado.get("buscado_em", 0.0),
        "total": len(modelos),
    }
    return modelos, status


modelos_db = _catalogo_direto()
modelos_openrouter, OPENROUTER_STATUS = _carregar_openrouter_free()
modelos_db.extend(modelos_openrouter)


def resumo_openrouter():
    """Frase curta sobre a procedência da fatia OpenRouter, para as legendas."""
    origem = OPENROUTER_STATUS.get("origem")
    total = OPENROUTER_STATUS.get("total", 0)
    if origem == "api":
        return f"OpenRouter Free: {total} modelos lidos ao vivo de /api/v1/models."
    if origem == "cache":
        momento = OPENROUTER_STATUS.get("buscado_em") or 0
        quando = (
            datetime.fromtimestamp(momento, tz=timezone.utc).strftime("%d/%m %H:%M UTC")
            if momento
            else "recentemente"
        )
        return f"OpenRouter Free: {total} modelos do cache local (lido em {quando})."
    return (
        f"OpenRouter Free: {total} modelos do snapshot embutido — "
        "não foi possível consultar /api/v1/models."
    )

df_modelos = pd.DataFrame(modelos_db)


def obter_info_modelo(uid_ou_modelo_id):
    """Retorna informacoes de um modelo pelo uid ou pelo modelo_id."""
    modelo = df_modelos[
        (df_modelos["uid"] == uid_ou_modelo_id)
        | (df_modelos["modelo_id"] == uid_ou_modelo_id)
    ]
    if not modelo.empty:
        return modelo.iloc[0].to_dict()
    return None


# Tarifas legadas para estimar sessões abertas antes da atualização.
_TARIFAS_LEGADAS = {
    "Anthropic::claude-fable-5": ("$10.00", "$50.00"),
    "Anthropic::claude-haiku-4-5-20251001": ("$1.00", "$5.00"),
    "Anthropic::claude-sonnet-5": ("$2.00", "$10.00"),
    "DeepSeek::deepseek-v4-flash": ("N/D", "N/D"),
    "Google Gemini::gemini-3.1-flash-lite": ("$0.25", "$1.50"),
    "Google Gemini::gemini-3.1-pro-preview": ("$2.00", "$12.00"),
    "Google Gemini::gemini-3.5-flash": ("$1.50", "$9.00"),
    "Groq::llama-3.1-8b-instant": ("$0.05", "$0.08"),
    "Groq::llama-3.3-70b-versatile": ("$0.59", "$0.79"),
    "Groq::meta-llama/llama-4-scout-17b-16e-instruct": ("$0.11", "$0.34"),
    "Groq::qwen/qwen3-32b": ("$0.29", "$0.59"),
    "Groq::qwen/qwen3.6-27b": ("$0.60", "$3.00"),
    "OpenAI::gpt-5.6-luna": ("$1.00", "$6.00"),
    "OpenAI::gpt-5.6-sol": ("$5.00", "$30.00"),
    "OpenAI::gpt-5.6-terra": ("$2.50", "$15.00"),
    "X.AI::grok-4.20-0309-non-reasoning": ("$12.50", "$25.00"),
    "X.AI::grok-4.20-0309-reasoning": ("$12.50", "$25.00"),
    "X.AI::grok-build-0.1": ("$10.00", "$20.00"),
}


def obter_tarifas(provedor, modelo_id):
    uid = f"{provedor}::{modelo_id}"
    atual = df_modelos.loc[df_modelos["uid"] == uid]
    if not atual.empty:
        linha = atual.iloc[0]
        return linha["custo_input_1M"], linha["custo_output_1M"]
    if uid in _TARIFAS_LEGADAS:
        return _TARIFAS_LEGADAS[uid]
    if not provedor:
        modelo = obter_info_modelo(modelo_id)
        if modelo:
            return modelo["custo_input_1M"], modelo["custo_output_1M"]
    return None


def obter_modelos_empresa(empresa):
    """Retorna todos os modelos de uma empresa."""
    return df_modelos[df_modelos["empresa"] == empresa]


def obter_modelos_tier(tier):
    """Retorna todos os modelos de um tier especifico."""
    return df_modelos[df_modelos["tier"] == tier]
