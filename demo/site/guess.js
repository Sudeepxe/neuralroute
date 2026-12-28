// Part of the demo only. NeuralRoute has no code that reads a prompt: it expects the task,
// difficulty and length to be given. These word rules fill in the task and length so that a
// visitor can start from text. Difficulty is never guessed.

const RULES = [
  ["summarization", /\b(summar(y|ies|i[sz]e|i[sz]ing)|tl;?dr|key points|shorten)\b/i],
  ["structured_output", /\b(json|csv|yaml|xml|table with|as a table)\b/i],
  ["code", /\b(code|function|python|javascript|typescript|java|rust|sql|regex|bug|debug|refactor|compile|unit tests?|api endpoint|race condition)\b/i],
  ["math", /\b(calculate|solve|equation|integral|derivative|probability|theorem|prove)\b|\d\s*[+*/^=]\s*\d/i],
  ["creative", /\b(poem|story|slogan|lyrics|song|haiku|tagline|fiction)\b/i],
  ["reasoning", /\b(why|compare|decide|trade-?offs?|plan|strategy|pros and cons|step by step|should (i|we))\b/i],
];

/** Task and rough length (about four characters per token) of a text. */
export function describeText(text) {
  const task = RULES.find(([, words]) => words.test(text))?.[0] ?? "qa";
  return { task, structured: task === "structured_output", length: Math.max(1, Math.ceil(text.trim().length / 4)) };
}
