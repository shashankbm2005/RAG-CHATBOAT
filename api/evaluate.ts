import {
  VercelRequestLike,
  VercelResponseLike,
  parseJsonBody,
  resolveActiveDataset,
  runEvaluationBenchmark,
} from './_rag';

export default async function handler(req: VercelRequestLike, res: VercelResponseLike) {
  if (req.method !== 'POST') {
    res.status(405).json({error: 'Method not allowed'});
    return;
  }

  try {
    const body = parseJsonBody(req.body);
    const topK = Number(body.top_k ?? 3);
    const threshold = Number(body.threshold ?? 0.35);
    const includeLlm = Boolean(body.include_llm ?? false);
    const model = typeof body.model === 'string' ? body.model : undefined;
    const customFile =
      body.custom_file && typeof body.custom_file === 'object'
        ? (body.custom_file as {filename?: string; content_base64?: string})
        : undefined;

    const dataset = resolveActiveDataset(customFile);
    const report = await runEvaluationBenchmark(dataset, topK, threshold, includeLlm, model);
    res.status(200).json(report);
  } catch (err) {
    res.status(400).json({
      error: err instanceof Error ? err.message : 'Failed to evaluate dataset.',
    });
  }
}
