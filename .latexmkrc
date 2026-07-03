# .latexmkrc — configuração do latexmk para o TCC (abntex2 + pdflatex)
# Localizado na raiz do projeto para ser lido independentemente do CWD.

# Compilador principal: pdflatex com synctex
$pdf_mode = 1;
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';

# -cd: muda para o diretório do arquivo .tex antes de compilar.
# Isso garante que \input{fixos/...} e \input{editaveis/...} sejam
# resolvidos corretamente quando o latexmk é invocado da raiz do projeto.
$do_cd = 1;

# Usar makeindex padrão (abntex2 não requer arquivo .ist customizado)
$makeindex = 'makeindex %O -o %D %S';

# Número máximo de recompilações para resolver referências cruzadas
$max_repeat = 5;

# Extensões de arquivos auxiliares a limpar com latexmk -c / -C
@generated_exts = qw(
  aux bbl blg idx ind lof lot out toc
  fls log fdb_latexmk synctex.gz ilg
  acn acr alg glg glo gls
);
