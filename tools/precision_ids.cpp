// Tokenize a prompt for precision checks; no inference or reference generation.
#include "../src/tokenizer.h"
#include <cstdlib>
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) return 1;
  GgufFile file(argv[1]);
  Tokenizer tok(file);
  std::ifstream src(argv[2], std::ios::binary);
  std::stringstream text;
  text << src.rdbuf();
  auto ids = tok.encode(text.str(), true);
  if (ids.empty() || tok.decode(ids) != text.str()) return 2;
  if (argc == 5) {
    const int n = std::max(1, atoi(argv[4]));
    if ((int)ids.size() < n) return 3;
    ids.resize(n);
  }
  std::ofstream out(argv[3]);
  for (size_t i = 0; i < ids.size(); ++i) out << (i ? "," : "") << ids[i];
  if (!out) return 4;
  printf("%zu tokens\n", ids.size());
}
