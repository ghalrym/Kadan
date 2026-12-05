# Embed a .metal source file as a C++ raw string literal header.
file(READ "${INPUT}" _content)
# Choose a delimiter that cannot appear in MSL source.
set(_delim "KADAN_MSL")
file(WRITE "${OUTPUT}"
  "#pragma once\n"
  "namespace kadan::metal {\n"
  "inline constexpr const char* ${SYMBOL} = R\"${_delim}(\n"
  "${_content}\n"
  ")${_delim}\";\n"
  "}  // namespace kadan::metal\n"
)
