LATEX ?= tectonic
ARTICLE_FIGURES := НИР7/results/habr/20261118
ARTICLE_IMAGES := $(addprefix $(ARTICLE_FIGURES)/, \
	figures/map.png \
	figures/pathloss_formula.png \
	pooled/fig_backbone.png \
	pooled/fig_noise.png \
	report/fig_synthetic.png)

.PHONY: all article example dist clean

all: article example

article:
	mkdir -p build
	$(LATEX) -o build article.tex

example:
	mkdir -p example/build
	cd example && $(LATEX) -o build example.tex

# Архив для Overleaf с метаданными и рисунками статьи.
dist: $(ARTICLE_IMAGES)
	rm -rf dist
	mkdir -p dist/misis-article
	cp misisarticle.cls article.tex metadata.tex README.md LICENSE dist/misis-article/
	for image in $(ARTICLE_IMAGES); do \
		mkdir -p "dist/misis-article/$$(dirname "$$image")" && \
		cp "$$image" "dist/misis-article/$$image" || exit 1; \
	done
	cd dist && zip -r misis-article.zip misis-article
	rm -rf dist/misis-article

clean:
	rm -rf build example/build dist
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.bcf *.run.xml *.xdv *.synctex.gz *.fls *.fdb_latexmk
	rm -f article.pdf example/example.pdf
