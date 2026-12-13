import {
  AVAILABLE_GROQ_MODELS,
  FALLBACK_RESPONSE,
  VercelRequestLike,
  VercelResponseLike,
  getDemoDataset,
  getGroqConfig,
} from './_rag';

export default async function handler(_req: VercelRequestLike, res: VercelResponseLike) {
  try {
    const dataset = getDemoDataset();
    const groq = getGroqConfig();
    const models = Array.from(new Set([groq.model, ...AVAILABLE_GROQ_MODELS]));

    res.status(200).json({
      ok: true,
      fallback_response: FALLBACK_RESPONSE,
      available_models: models,
      llm: {
        configured: groq.configured,
        model: groq.model,
        message: groq.configured
          ? `Groq API configured (Model: ${groq.model}).`
          : 'Groq API key is not configured. Running in Retrieval-Only Testing Mode.',
      },
      dataset: dataset.summary,
    });
  } catch (err) {
    res.status(500).json({
      ok: false,
      error: err instanceof Error ? err.message : 'Failed to initialize dataset.',
    });
  }
}
