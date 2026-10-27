import re, sys
src = open(sys.argv[1]).read()
# last definition of _LSK_SRC wins
m = list(re.finditer(r'_LSK_SRC = r"""(.*?)"""', src, re.S))[-1]
open(sys.argv[2], "w").write(m.group(1))
