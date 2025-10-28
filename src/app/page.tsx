"use client";

import { useMemo, useState } from "react";

type Token = {
  text: string;
  index: number;
};

type DistanceMetric = "cosine" | "dot" | "euclidean" | "manhattan";

const tokenText =
  "Large language models process text as tokens. Managing those tokens determines how much context a model can remember at once.";

const baseTokens: Token[] = tokenText.split(" ").map((word, index) => ({
  text: word.replace(/[^\w']/g, ""),
  index,
}));

const embeddingExamples = [
  {
    label: "Token",
    detail: "LLM",
    vector: [0.91, 0.25, -0.12, 0.53],
    insight: "High values on knowledge dimensions make this close to other AI-related tokens.",
  },
  {
    label: "Token",
    detail: "context",
    vector: [0.34, 0.82, -0.08, 0.41],
    insight: "Strong alignment with sequencing and memory dimensions.",
  },
  {
    label: "Token",
    detail: "window",
    vector: [0.21, 0.64, 0.12, 0.58],
    insight: "Captures spatial/structural meaning with positive coordinates.",
  },
];

const vectorizationModes = [
  {
    name: "Bag-of-Words",
    description:
      "Counts how many times each word appears. Great for exact keyword matches but ignores order and deeper meaning.",
    strengths: ["Simple", "Fast for small vocabularies"],
    tradeoffs: ["No semantic awareness", "Vocabulary grows quickly"],
  },
  {
    name: "TF-IDF",
    description:
      "Weights words by how unique they are across documents. Helpful for spotlighting distinguishing terms.",
    strengths: ["Highlights important words", "Less sensitive to stop words"],
    tradeoffs: ["Still sparse", "Ignores synonyms"],
  },
  {
    name: "Neural Embeddings",
    description:
      "Transformer encoders learn dense vectors so that similar meanings cluster together in the vector space.",
    strengths: ["Captures semantics", "Works across languages"],
    tradeoffs: ["Requires model inference", "Vectors are dense floats"],
  },
];

const searchVectors = {
  query: {
    label: "Query: \"How do we ground LLM answers?\"",
    vector: [0.88, 0.42, 0.21, 0.73],
  },
  docs: [
    {
      label: "Doc A — Retrieval Augmentation",
      vector: [0.91, 0.39, 0.28, 0.69],
    },
    {
      label: "Doc B — Token Limits",
      vector: [0.54, 0.81, -0.11, 0.32],
    },
    {
      label: "Doc C — Evaluation Metrics",
      vector: [0.44, 0.27, 0.66, 0.18],
    },
    {
      label: "Doc D — Knowledge Graphs",
      vector: [0.72, 0.33, 0.25, 0.85],
    },
  ],
};

const ragPipeline = [
  {
    title: "1. Ingest & Chunk",
    description:
      "Split documents into semantic chunks (~512 tokens) with overlap so the model receives coherent passages.",
    takeaway: "Good chunking preserves context without exceeding window limits.",
  },
  {
    title: "2. Embed",
    description:
      "Use a bi-encoder to map each chunk to a dense vector. Cache embeddings and store metadata for filtering.",
    takeaway: "Unit-normalized vectors make cosine, dot, and L2 equivalent rankings.",
  },
  {
    title: "3. Retrieve",
    description:
      "Search the vector index (often hybrid with BM25) to collect the top-k relevant passages for the query.",
    takeaway: "Approximate nearest-neighbor indexes like HNSW and IVF balance recall and speed.",
  },
  {
    title: "4. Rerank & Diversify",
    description:
      "A cross-encoder reranker and MMR pruning ensure the context contains precise and non-redundant evidence.",
    takeaway: "Diversity prevents your prompt from repeating near-duplicate facts.",
  },
  {
    title: "5. Compose Prompt",
    description:
      "Assemble formatted context with citations, guardrails, and instructions before calling the generator.",
    takeaway: "Grounded answers reduce hallucinations and surface provenance.",
  },
];

const graphNodes = [
  { id: "user", label: "Question", x: 50, y: 120 },
  { id: "project", label: "Project", x: 220, y: 60 },
  { id: "funding", label: "Funding", x: 380, y: 100 },
  { id: "organization", label: "Org", x: 220, y: 180 },
  { id: "city", label: "City", x: 380, y: 200 },
];

const graphEdges = [
  { from: "user", to: "project", label: "asks about" },
  { from: "project", to: "organization", label: "run by" },
  { from: "organization", to: "funding", label: "funded by" },
  { from: "organization", to: "city", label: "located in" },
];

const steps = [
  {
    id: "tokenization",
    title: "Tokenization & Context Windows",
  },
  {
    id: "embeddings",
    title: "Embeddings",
  },
  {
    id: "vectorization",
    title: "Vectorization Choices",
  },
  {
    id: "distance",
    title: "Vector Search Distances",
  },
  {
    id: "rag",
    title: "Retrieval-Augmented Generation",
  },
  {
    id: "graphrag",
    title: "GraphRAG",
  },
] as const;

type StepId = (typeof steps)[number]["id"];

const metricLabels: Record<DistanceMetric, string> = {
  cosine: "Cosine similarity (higher is better)",
  dot: "Dot product (higher is better)",
  euclidean: "Euclidean distance (lower is better)",
  manhattan: "Manhattan distance (lower is better)",
};

function calculateSimilarity(metric: DistanceMetric, vectorA: number[], vectorB: number[]) {
  if (metric === "cosine") {
    const dot = vectorA.reduce((acc, val, idx) => acc + val * vectorB[idx], 0);
    const normA = Math.sqrt(vectorA.reduce((acc, val) => acc + val * val, 0));
    const normB = Math.sqrt(vectorB.reduce((acc, val) => acc + val * val, 0));
    return dot / (normA * normB);
  }
  if (metric === "dot") {
    return vectorA.reduce((acc, val, idx) => acc + val * vectorB[idx], 0);
  }
  if (metric === "euclidean") {
    return Math.sqrt(
      vectorA.reduce((acc, val, idx) => acc + Math.pow(val - vectorB[idx], 2), 0),
    );
  }
  return vectorA.reduce((acc, val, idx) => acc + Math.abs(val - vectorB[idx]), 0);
}

export default function Home() {
  const [activeStep, setActiveStep] = useState<StepId>("tokenization");
  const [windowSize, setWindowSize] = useState(12);
  const [metric, setMetric] = useState<DistanceMetric>("cosine");
  const [ragStage, setRagStage] = useState(0);

  const sortedDocs = useMemo(() => {
    return searchVectors.docs
      .map((doc) => {
        const score = calculateSimilarity(metric, searchVectors.query.vector, doc.vector);
        return { ...doc, score };
      })
      .sort((a, b) => {
        if (metric === "cosine" || metric === "dot") {
          return b.score - a.score;
        }
        return a.score - b.score;
      });
  }, [metric]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/60 backdrop-blur px-6 py-8">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <p className="text-sm uppercase tracking-[0.3em] text-slate-400">Interactive Primer</p>
            <h1 className="text-3xl font-semibold text-slate-50 md:text-4xl">
              Retrieval-Augmented Intelligence Journey
            </h1>
          </div>
          <p className="max-w-xl text-sm text-slate-300">
            Explore how modern language model stacks transform raw text into grounded answers. Click through each stage and use the
            interactive controls to see the mechanics in action.
          </p>
        </div>
      </header>
      <main className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-10 lg:flex-row">
        <nav className="flex shrink-0 snap-y snap-mandatory flex-row gap-3 overflow-x-auto border-b border-slate-800 pb-4 lg:flex-col lg:border-b-0 lg:border-r lg:pb-0 lg:pr-6">
          {steps.map((step) => {
            const isActive = activeStep === step.id;
            const stepNumber = steps.findIndex((s) => s.id === step.id) + 1;

            return (
            <button
              key={step.id}
              onClick={() => setActiveStep(step.id)}
              className={`rounded-xl border px-4 py-3 text-left transition-colors lg:min-w-[220px] ${
                isActive
                  ? "border-cyan-400 bg-cyan-400/10 text-cyan-100"
                  : "border-transparent bg-slate-900/60 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
              }`}
            >
              <p
                className={`text-xs font-semibold uppercase tracking-[0.2em] ${
                  isActive ? "text-cyan-300" : "text-slate-400"
                }`}
              >
                Step {stepNumber}
              </p>
              <p className="text-sm font-medium">{step.title}</p>
            </button>
          );
          })}
        </nav>
        <section className="flex-1 space-y-10 pb-16">
          {activeStep === "tokenization" && (
            <div className="space-y-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-8 shadow-xl shadow-cyan-500/5">
              <header className="space-y-2">
                <h2 className="text-2xl font-semibold text-cyan-200">Tokenization & Context Windows</h2>
                <p className="text-sm text-slate-300">
                  LLMs read text as tokens. The context window defines how many tokens can be processed at once—if we exceed it, the
                  earliest tokens fall out of memory. Drag the slider to watch the window expand.
                </p>
              </header>
              <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
                <label className="flex items-center gap-4 text-sm text-slate-200">
                  <span className="font-medium text-slate-100">Window size</span>
                  <input
                    type="range"
                    min={4}
                    max={baseTokens.length}
                    value={windowSize}
                    onChange={(event) => setWindowSize(Number(event.target.value))}
                    className="w-52 accent-cyan-400"
                  />
                  <span className="rounded-full border border-cyan-400/40 px-3 py-1 text-xs text-cyan-200">{windowSize} tokens</span>
                </label>
                <div className="rounded-2xl border border-slate-800 bg-slate-950 px-4 py-3 text-xs text-slate-300">
                  Remaining room: {Math.max(0, baseTokens.length - windowSize)} tokens before truncation
                </div>
              </div>
              <div className="grid gap-2 rounded-2xl border border-slate-800 bg-slate-950/80 p-4 sm:grid-cols-2 lg:grid-cols-3">
                {baseTokens.map((token) => (
                  <span
                    key={token.index}
                    className={`rounded-xl px-3 py-2 text-sm transition-all ${
                      token.index < windowSize
                        ? "bg-cyan-500/20 text-cyan-100 shadow-inner shadow-cyan-500/20"
                        : "bg-slate-900 text-slate-500"
                    }`}
                  >
                    <span className="block text-[10px] uppercase tracking-[0.2em] text-slate-500">#{token.index + 1}</span>
                    {token.text}
                  </span>
                ))}
              </div>
              <p className="text-xs text-slate-400">
                Tip: Some enterprise models stretch to &gt;200k tokens, but retrieval is still vital so you only send the most relevant slices
                of knowledge.
              </p>
            </div>
          )}

          {activeStep === "embeddings" && (
            <div className="space-y-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-8 shadow-xl shadow-purple-500/5">
              <header className="space-y-2">
                <h2 className="text-2xl font-semibold text-purple-200">Embedding Space Explorer</h2>
                <p className="text-sm text-slate-300">
                  Embeddings turn tokens or chunks into dense numeric vectors. Proximity in this space equals semantic similarity. Hover
                  each token to inspect its coordinates.
                </p>
              </header>
              <div className="grid gap-4 md:grid-cols-3">
                {embeddingExamples.map((item) => (
                  <article
                    key={item.detail}
                    className="group rounded-2xl border border-purple-500/40 bg-slate-950/80 p-4 transition-transform hover:-translate-y-1 hover:border-purple-300/60"
                  >
                    <p className="text-xs uppercase tracking-[0.3em] text-purple-300">{item.label}</p>
                    <h3 className="text-xl font-semibold text-slate-50">{item.detail}</h3>
                    <div className="mt-3 grid grid-cols-2 gap-2 text-xs text-slate-300">
                      {item.vector.map((value, index) => (
                        <span key={index} className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1">
                          d{index + 1}: <span className="font-mono text-purple-200">{value.toFixed(2)}</span>
                        </span>
                      ))}
                    </div>
                    <p className="mt-4 text-xs text-slate-400">{item.insight}</p>
                  </article>
                ))}
              </div>
              <div className="rounded-2xl border border-purple-500/30 bg-purple-500/10 p-4 text-xs text-purple-100">
                Nearby embeddings cluster by meaning: “RAG” sits close to “retrieval” and “grounding,” but far from unrelated tokens like
                “banana.”
              </div>
            </div>
          )}

          {activeStep === "vectorization" && (
            <div className="space-y-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-8 shadow-xl shadow-indigo-500/5">
              <header className="space-y-2">
                <h2 className="text-2xl font-semibold text-indigo-200">Vectorization Strategies</h2>
                <p className="text-sm text-slate-300">
                  Vectorization is the broader task of turning documents into numerical features. Compare traditional sparse methods with
                  neural embeddings.
                </p>
              </header>
              <div className="grid gap-4 md:grid-cols-3">
                {vectorizationModes.map((mode) => (
                  <article key={mode.name} className="rounded-2xl border border-indigo-400/40 bg-slate-950/80 p-5">
                    <h3 className="text-lg font-semibold text-slate-50">{mode.name}</h3>
                    <p className="mt-2 text-xs text-slate-300">{mode.description}</p>
                    <div className="mt-4 space-y-3 text-xs text-slate-200">
                      <div>
                        <p className="font-semibold text-indigo-200">Strengths</p>
                        <ul className="mt-1 space-y-1 text-slate-300">
                          {mode.strengths.map((strength) => (
                            <li key={strength} className="flex items-center gap-2">
                              <span className="inline-flex h-1.5 w-1.5 rounded-full bg-indigo-400" />
                              {strength}
                            </li>
                          ))}
                        </ul>
                      </div>
                      <div>
                        <p className="font-semibold text-indigo-200">Trade-offs</p>
                        <ul className="mt-1 space-y-1 text-slate-300">
                          {mode.tradeoffs.map((tradeoff) => (
                            <li key={tradeoff} className="flex items-center gap-2">
                              <span className="inline-flex h-1.5 w-1.5 rounded-full bg-rose-400" />
                              {tradeoff}
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
              <div className="rounded-2xl border border-indigo-400/30 bg-indigo-400/10 p-4 text-xs text-indigo-100">
                Modern RAG stacks often pair lexical vectors (BM25) with neural embeddings using Reciprocal Rank Fusion for robust
                coverage.
              </div>
            </div>
          )}

          {activeStep === "distance" && (
            <div className="space-y-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-8 shadow-xl shadow-emerald-500/5">
              <header className="space-y-2">
                <h2 className="text-2xl font-semibold text-emerald-200">Distance Metrics in Action</h2>
                <p className="text-sm text-slate-300">
                  Different indexes optimise different distance metrics. Choose one to see how the ranking of candidates shifts. With
                  unit-normalized embeddings, cosine, dot, and L2 produce the same order.
                </p>
              </header>
              <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
                <label className="flex items-center gap-3 text-sm text-slate-200">
                  <span className="font-medium text-slate-100">Metric</span>
                  <select
                    value={metric}
                    onChange={(event) => setMetric(event.target.value as DistanceMetric)}
                    className="rounded-xl border border-emerald-400/40 bg-slate-950 px-3 py-2 text-xs text-emerald-100 focus:border-emerald-300 focus:outline-none"
                  >
                    <option value="cosine">Cosine</option>
                    <option value="dot">Dot Product</option>
                    <option value="euclidean">Euclidean (L2)</option>
                    <option value="manhattan">Manhattan (L1)</option>
                  </select>
                </label>
                <p className="rounded-2xl border border-emerald-400/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-100">
                  {metricLabels[metric]}
                </p>
              </div>
              <div className="grid gap-4 rounded-2xl border border-slate-800 bg-slate-950/80 p-4 md:grid-cols-2">
                <article className="rounded-2xl border border-emerald-400/30 bg-slate-900 p-4 text-xs text-slate-300">
                  <h3 className="text-sm font-semibold text-emerald-200">Query Vector</h3>
                  <p className="mt-1 text-slate-400">{searchVectors.query.label}</p>
                  <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-xs text-emerald-100">
                    {searchVectors.query.vector.map((value, index) => (
                      <span key={index} className="rounded-lg border border-slate-800/80 bg-slate-950 px-2 py-1">
                        q{index + 1}: {value.toFixed(2)}
                      </span>
                    ))}
                  </div>
                </article>
                <article className="rounded-2xl border border-emerald-400/30 bg-slate-900 p-4 text-xs text-slate-300">
                  <h3 className="text-sm font-semibold text-emerald-200">Ranked Candidates</h3>
                  <ul className="mt-2 space-y-3">
                    {sortedDocs.map((doc, index) => (
                      <li key={doc.label} className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-2">
                        <div className="flex items-center justify-between">
                          <p className="text-sm text-slate-200">#{index + 1}</p>
                          <p className="font-semibold text-emerald-100">{doc.label}</p>
                          <p className="font-mono text-[10px] text-emerald-300">
                            {metric === "cosine" || metric === "dot" ? "Score" : "Distance"}: {doc.score.toFixed(3)}
                          </p>
                        </div>
                      </li>
                    ))}
                  </ul>
                </article>
              </div>
              <p className="text-xs text-slate-400">
                Manhattan distance (L1) can reorder results because it measures per-dimension absolute differences—useful for sparse
                vectors or when magnitudes matter.
              </p>
            </div>
          )}

          {activeStep === "rag" && (
            <div className="space-y-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-8 shadow-xl shadow-cyan-500/5">
              <header className="space-y-2">
                <h2 className="text-2xl font-semibold text-cyan-200">RAG Pipeline Builder</h2>
                <p className="text-sm text-slate-300">
                  Step through the retrieval-augmented generation pipeline to see how external knowledge grounds an answer.
                </p>
              </header>
              <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
                <div className="flex items-center gap-2">
                  {ragPipeline.map((stage, index) => (
                    <button
                      key={stage.title}
                      onClick={() => setRagStage(index)}
                      className={`h-12 w-12 rounded-full border text-sm font-semibold transition-all ${
                        ragStage === index
                          ? "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                          : "border-slate-700 bg-slate-950 text-slate-400 hover:border-cyan-400/40 hover:text-cyan-100"
                      }`}
                    >
                      {index + 1}
                    </button>
                  ))}
                </div>
                <p className="rounded-2xl border border-cyan-400/40 bg-cyan-500/10 px-4 py-3 text-xs text-cyan-100">
                  {ragPipeline[ragStage].takeaway}
                </p>
              </div>
              <article className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6">
                <h3 className="text-lg font-semibold text-slate-100">{ragPipeline[ragStage].title}</h3>
                <p className="mt-2 text-sm text-slate-300">{ragPipeline[ragStage].description}</p>
                <div className="mt-6 grid gap-3 text-xs text-slate-400 md:grid-cols-5">
                  {ragPipeline.map((stage, index) => (
                    <div
                      key={stage.title}
                      className={`rounded-2xl border px-3 py-2 ${
                        index <= ragStage
                          ? "border-cyan-400/60 bg-cyan-500/10 text-cyan-100"
                          : "border-slate-800 bg-slate-900"
                      }`}
                    >
                      <p className="text-[10px] uppercase tracking-[0.2em] text-slate-500">Step {index + 1}</p>
                      <p className="font-semibold text-xs">{stage.title.replace(/^[0-9]+\.\s*/, "")}</p>
                    </div>
                  ))}
                </div>
              </article>
              <p className="text-xs text-slate-400">
                Bonus: Techniques like HyDE synthesize hypothetical documents to improve recall; rerankers like Cohere Rerank or MonoT5
                sharpen precision before prompting.
              </p>
            </div>
          )}

          {activeStep === "graphrag" && (
            <div className="space-y-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-8 shadow-xl shadow-fuchsia-500/5">
              <header className="space-y-2">
                <h2 className="text-2xl font-semibold text-fuchsia-200">GraphRAG Navigator</h2>
                <p className="text-sm text-slate-300">
                  GraphRAG builds a knowledge graph so the retriever can follow relationships instead of isolated chunks. Hover nodes to
                  reveal how connected knowledge flows.
                </p>
              </header>
              <div className="overflow-hidden rounded-3xl border border-fuchsia-400/40 bg-slate-950/90 p-4">
                <svg viewBox="0 0 440 260" className="h-72 w-full">
                  <defs>
                    <radialGradient id="nodeGlow" cx="50%" cy="50%" r="50%">
                      <stop offset="0%" stopColor="#f0abfc" stopOpacity="0.8" />
                      <stop offset="100%" stopColor="#c026d3" stopOpacity="0.1" />
                    </radialGradient>
                  </defs>
                  {graphEdges.map((edge) => {
                    const from = graphNodes.find((node) => node.id === edge.from)!;
                    const to = graphNodes.find((node) => node.id === edge.to)!;
                    return (
                      <g key={`${edge.from}-${edge.to}`}>
                        <line
                          x1={from.x}
                          y1={from.y}
                          x2={to.x}
                          y2={to.y}
                          stroke="rgba(240, 171, 252, 0.35)"
                          strokeWidth={2}
                          strokeDasharray="4 6"
                        />
                        <text
                          x={(from.x + to.x) / 2}
                          y={(from.y + to.y) / 2 - 6}
                          textAnchor="middle"
                          className="fill-fuchsia-200 text-[10px]"
                        >
                          {edge.label}
                        </text>
                      </g>
                    );
                  })}
                  {graphNodes.map((node) => (
                    <g key={node.id}>
                      <circle
                        cx={node.x}
                        cy={node.y}
                        r={28}
                        fill="url(#nodeGlow)"
                        className="transition-all duration-300 hover:scale-105"
                      />
                      <circle
                        cx={node.x}
                        cy={node.y}
                        r={24}
                        fill="rgba(24, 24, 37, 0.9)"
                        stroke="rgba(240, 171, 252, 0.6)"
                        strokeWidth={2}
                      />
                      <text x={node.x} y={node.y + 4} textAnchor="middle" className="fill-fuchsia-100 text-xs font-semibold">
                        {node.label}
                      </text>
                    </g>
                  ))}
                </svg>
              </div>
              <div className="grid gap-3 text-xs text-slate-300 md:grid-cols-3">
                <div className="rounded-2xl border border-fuchsia-400/30 bg-fuchsia-500/10 p-4">
                  <p className="font-semibold text-fuchsia-100">Extract</p>
                  <p className="mt-1">
                    Use an LLM or IE pipeline to identify entities, relations, and generate local summaries attached to each node.
                  </p>
                </div>
                <div className="rounded-2xl border border-fuchsia-400/30 bg-fuchsia-500/10 p-4">
                  <p className="font-semibold text-fuchsia-100">Traverse</p>
                  <p className="mt-1">
                    Given a query, expand relevant neighborhoods (e.g., projects → orgs → funding) to gather multi-hop evidence.
                  </p>
                </div>
                <div className="rounded-2xl border border-fuchsia-400/30 bg-fuchsia-500/10 p-4">
                  <p className="font-semibold text-fuchsia-100">Compose</p>
                  <p className="mt-1">
                    Merge graph summaries with retrieved text for a narrative that stays concise while covering relationships.
                  </p>
                </div>
              </div>
              <p className="text-xs text-slate-400">
                GraphRAG shines for investigative or analytical questions where understanding relationships (who funded whom, how events
                connect) is more important than isolated snippets.
              </p>
            </div>
          )}
        </section>
      </main>
      <footer className="border-t border-slate-800 bg-slate-900/60 px-6 py-6 text-center text-xs text-slate-500">
        Built with ❤️ to demystify retrieval-augmented intelligence. Experiment, adapt, and keep iterating on your pipelines.
      </footer>
    </div>
  );
}
