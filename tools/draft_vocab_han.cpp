// Build a Han supplement for a reduced draft head from the model's own GGUF
// vocabulary. No prompts, outputs, or evaluation data are used. The main model
// still verifies drafts over the full vocabulary.
//
// Usage: draft_vocab_han MODEL.gguf scripts/draft-vocab/han-248320.txt
#include "../src/tokenizer.h"
#include <cstdio>
#include <fstream>

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  GgufFile gguf(argv[1]);
  Tokenizer tok(gguf);
  const auto* types = gguf.get_ints("tokenizer.ggml.token_type");
  if (!types || types->size() != 248320) return 2;
  std::ofstream f(argv[2]);
  if (!f) return 3;
  int singles = 0, words = 0;
  std::vector<int> phrases;
  for (int i = 0; i < (int)types->size(); ++i) {
    const auto s = tok.piece(i);
    if (s.size() < 3) continue;
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    if (p[0] < 0xe4 || p[0] > 0xe9 || (p[0] == 0xe4 && p[1] < 0xb8) ||
        (p[1] & 0xc0) != 0x80 || (p[2] & 0xc0) != 0x80)
      continue;
    if (s.size() == 3) {
      f << i << '\n';
      ++singles;
    } else {
      phrases.push_back(i);
    }
  }
  for (int id : phrases) {
    f << id << '\n';
    ++words;
  }
  printf("%d single Han characters, %d Han-led words\n", singles, words);
  f.close();
  return f.fail();
}
