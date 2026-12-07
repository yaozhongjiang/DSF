import re,sys
p=sys.argv[1]; s=open(p).read()
s=re.sub(r'\\cmidrule\\DIF(?:add|del)(?:FL)?\{\(([^)]*)\)\}\{\\DIF(?:add|del)(?:FL)?\{([^}]*)\}\}', r'\\cmidrule(\1){\2}', s)
s=re.sub(r'\\cmidrule\{\\DIF(?:add|del)(?:FL)?\{([^}]*)\}\}', r'\\cmidrule{\1}', s)
# Drop deleted sectioning commands (they would render as empty numbered headings).
B=r'(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*'
s=re.sub(r'\\(?:sub)*(?:section|paragraph)\*?\{\\DIFdel\{'+B+r'\}\}\s*%DIFAUXCMD\n(?:%DIFAUXCMD\n)?(?:\\addtocounter\{\w+\}\{-1\}%DIFAUXCMD\n?)?', '', s)
# (a) added text not ending in a space, followed by a space and a word
s=re.sub(r'([^\s])\}(\\DIFaddend(?:FL)?) +(?=[A-Za-z0-9(\[$])', r'\1}\2{} ', s)
# (b) a deletion block between two words: visible text before it has no space
s=re.sub(r'([^\s}])(\\DIFdelbegin(?:FL)? (?:(?!\\DIFdelend).)*?\\DIFdelend(?:FL)?) +(?=[A-Za-z0-9(\[$])', r'\1\2{} ', s, flags=re.S)
open(p,'w').write(s)
