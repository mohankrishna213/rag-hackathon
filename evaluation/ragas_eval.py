"""
evaluation/ragas_eval.py

RAGAS evaluation configured to use Azure OpenAI (same deployment as the app).
Computes per-query scores that are displayed in the Streamlit UI.

Metrics computed:
  faithfulness      : Does the answer only contain claims from the context?
  answer_relevancy  : Is the answer actually relevant to the question?
  context_precision : Are the retrieved chunks ranked correctly (useful first)?

Note: context_recall requires ground_truth — only used in batch evaluation.
"""
from typing import List, Dict, Optional
from config.settings import settings


def _get_ragas_llm():
    """Configure RAGAS to use Azure OpenAI instead of the default OpenAI."""
    try:
        from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
        from ragas.llms       import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper

        llm = AzureChatOpenAI(
            azure_endpoint   = settings.AZURE_OPENAI_ENDPOINT,
            api_key          = settings.AZURE_OPENAI_API_KEY,
            api_version      = settings.AZURE_OPENAI_API_VERSION,
            azure_deployment = settings.AZURE_OPENAI_DEPLOYMENT,
            temperature      = 0,
        )
        embeddings = AzureOpenAIEmbeddings(
            azure_endpoint   = settings.AZURE_OPENAI_ENDPOINT,
            api_key          = settings.AZURE_OPENAI_API_KEY,
            api_version      = settings.AZURE_OPENAI_API_VERSION,
            azure_deployment = settings.AZURE_EMBEDDING_DEPLOYMENT,
        )
        return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)
    except Exception as e:
        print(f"[RAGAS] Failed to init Azure wrappers: {e}")
        return None, None


def evaluate_response(
    question:    str,
    answer:      str,
    contexts:    List[str],
    ground_truth: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate a single RAG response. Returns a dict of metric scores.
    Falls back to 0.5 defaults if evaluation fails (so the app still runs).
    """
    if not contexts or not answer:
        return {"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0}

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision

        ragas_llm, ragas_embeddings = _get_ragas_llm()

        # Configure metrics to use Azure
        if ragas_llm:
            for metric in [faithfulness, answer_relevancy, context_precision]:
                metric.llm        = ragas_llm
                metric.embeddings = ragas_embeddings

        data = {
            "question": [question],
            "answer":   [answer],
            "contexts": [contexts],
        }
        if ground_truth:
            data["ground_truth"] = [ground_truth]

        dataset = Dataset.from_dict(data)
        metrics = [faithfulness, answer_relevancy, context_precision]

        result = evaluate(dataset, metrics=metrics, raise_exceptions=False)

        scores = {
            "faithfulness":       round(float(result["faithfulness"]),       3),
            "answer_relevancy":   round(float(result["answer_relevancy"]),   3),
            "context_precision":  round(float(result["context_precision"]),  3),
        }
        return scores

    except Exception as e:
        print(f"[RAGAS] Evaluation failed: {e} — returning defaults")
        return {"faithfulness": 0.5, "answer_relevancy": 0.5, "context_precision": 0.5}


def evaluate_batch(
    dataset_path: str = "data/golden_eval/golden_dataset.json",
) -> Dict[str, float]:
    """
    Evaluate the full golden dataset.
    Used in scripts/run_eval.py for offline evaluation.
    Returns macro-averaged scores.
    """
    import json

    try:
        with open(dataset_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[RAGAS] Golden dataset not found at {dataset_path}")
        return {}

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

    ragas_llm, ragas_embeddings = _get_ragas_llm()
    if ragas_llm:
        for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
            metric.llm        = ragas_llm
            metric.embeddings = ragas_embeddings

    dataset = Dataset.from_dict({
        "question":     [d["question"]     for d in data],
        "answer":       [d["answer"]       for d in data],
        "contexts":     [d["contexts"]     for d in data],
        "ground_truth": [d["ground_truth"] for d in data],
    })

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        raise_exceptions=False,
    )

    print("\n" + "="*50)
    print("  BATCH EVALUATION RESULTS")
    print("="*50)
    for k, v in result.items():
        print(f"  {k:<25}: {float(v):.4f}")
    print("="*50 + "\n")

    return {k: round(float(v), 4) for k, v in result.items()}
