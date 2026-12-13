import {
  AVAILABLE_GROQ_MODELS,
  FALLBACK_RESPONSE,
  VercelRequestLike,
  VercelResponseLike,
  getGroqConfig,
  indexDatasetFromBytes,
  parseJsonBody,
} from './_rag';

export default async function handler(req: VercelRequestLike, res: VercelResponseLike) {
  if (req.method !== 'POST') {
    res.status(405).json({error: 'Method not allowed'});
    return;
  }

  try {
    const body = parseJsonBody(req.body);
    const filename = typeof body.filename === 'string' ? body.filename : 'uploaded.csv';
    const contentBase64 = typeof body.content_base64 === 'string' ? body.content_base64 : '';
    if (!contentBase64) {
      res.status(400).json({error: 'Uploaded file content is empty.'});
      return;
    }

    const rawBytes = Buffer.from(contentBase64, 'base64');
    const dataset = indexDatasetFromBytes(rawBytes, filename, false);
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
    res.status(400).json({
      error: err instanceof Error ? err.message : 'Failed to parse uploaded dataset.',
    });
  }
}
