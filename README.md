# Снижение смещения оценки показателя затухания LoRa по пассивным данным Meshtastic

Соловьев Вадим Дмитриевич, БПМ-23-ПО-1, НИТУ «МИСИС».

Научный руководитель — Курочкин Илья Ильич.

Статья по НИР7 для курса «Научное письмо». Оформлена по [шаблону МИСИС](https://github.com/sadekovlar/misis-article-latex). Лицензия класса оформления — LPPL 1.3c (`LICENSE`). [Публикация на Хабре](https://habr.com/ru/articles/1111726/).

## Сборка

PDF собирается автоматически в GitHub Actions. Готовый файл: **Actions → Build → успешный запуск → Artifacts → article.pdf**.

Локально, с установленным Tectonic:

```sh
make article
```

Результат — `build/article.pdf`. В Overleaf: компилятор **XeLaTeX**, главный файл — `article.tex`.
