import { Tokenizer } from "@huggingface/tokenizers";
import { readFileSync } from "node:fs";
import path from "node:path";
let tokenizer: Tokenizer | undefined;
export function qwenTokenizer() {
  if (!tokenizer) tokenizer=new Tokenizer(JSON.parse(readFileSync(path.join(process.cwd(),'assets/qwen-tokenizer.json'),'utf8')),{});
  return tokenizer;
}
export function tokenIds(text: string) { return qwenTokenizer().encode(text,{add_special_tokens:false}).ids; }
export function countTokens(text: string) { return tokenIds(text).length; }
