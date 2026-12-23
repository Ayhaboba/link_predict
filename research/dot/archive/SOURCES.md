# DOGE: проверка минутного источника

Официальный Bybit V5 /market/kline с interval=1 вернул HTTP 403 на один запланированный исторический тест публичной точки. Ограничения не обходились. Права на перепаковку/публикацию сырых данных Bybit не предоставлены. Независимый AIHedged Bybit tick-архив помечен CC BY 4.0, но заявлен только до 19 апреля 2026 и конкретные файлы в этой среде недоступны; не использовался.

Фактически прочитаны минутные OHLCV другой биржи: нативный перп DOGE Hyperliquid, dataset Hydromancer Reservoir candles_1m, карточка CC BY 4.0. Снапшот репозитория bd39d99988d8f8248898bb6bba36ea839bf63e36. Для файла 5 января подтверждены ответ с этим commit, 4 899 231 байт ожидаемой длины и начальная сигнатура PAR1, но полное скачивание файла по canonical blob URL не удалось (таймаут CDN); это не утверждение о целостности файла. Содержимое строк получено из официального Hugging Face Data Viewer (/filter, максимум 100 строк на запрос). Индекс отмечен partial=true; для дат с получением всех заявленных страниц это означает доступность всех строк в данном view, не доказанное полное покрытие underlying feed. Ответы сохранены хешами без публикации лишних рынков.

|UTC-дата|Роль|Получено проверенных минут|Сообщил viewer|Неполнота к 1440|
|---|---|---:|---:|---:|
|2025-11-24|Одна дата подготовки|900|1415|540|
|2026-01-05|Начало сложного периода|900|1419|540|
|2026-06-08|Начало позднего периода|1416|1416|24|
|Итого|Тест получения|3216|4250|1104|

Поля: market DOGE/native Hyperliquid perp, время начала свечи UTC Unix ms (в источнике UTC timestamp[us]), фактические цены открытие/максимум/минимум/закрытие и положительный торговый объём в DOGE. Turnover пустой, не вычисляли как volume×close. Записи отсортированы на выходе, без дубликатов, OHLC в правильном порядке. Список пробелов в out/viewer-gaps.csv. Пустую минуту нельзя однозначно считать безторговой: возможны пропуск загрузки страницы, upstream archive omission либо отсутствие сделки. Во все дырки данные не подставлялись. Ни спреда, ни уровней стакана, ни времени исполнения, ни фактического исторического funding здесь нет. Показатель для полного недельного теста не вычислен. Дополнительные две OFF недели не получены.

Минимум стоимости ордера по официальной документации Hyperliquid — 10 USD; исходные 10 cash / 9.90 max не допускают сделку. Наличие текущего lot step 1 DOGE по открытому стороннему описанию — условие сценария, не проверенная историческая мета. Официальное чтение /info meta не ответило. Документированный текущий базовый taker 0.045% на сторону и почасовой funding сами по себе не подтверждают историческую стоимость исполнения. Рыночные результаты не рассчитывались в этом аудите источника.

## Источники
- [Hydromancer Reservoir, карточка CC BY 4.0](https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir), атрибуция Hydromancer / Joshua Yap, [Mendeley DOI](https://doi.org/10.17632/rkbys3pj2h.1). Изменения: фильтр DOGE/native-perp, UTC ms, выборка фиксированных старых дней, без заполнения пропусков.
- [Hugging Face Data Viewer: фильтрация](https://huggingface.co/docs/dataset-viewer/filter).
- [Bybit Kline API](https://bybit-exchange.github.io/docs/v5/market/kline), [официальные условия](https://www.bybit.com/common-static/compliance/legal/BYBIT/df1923006718fbba8ba70d7d762b9866.pdf#page=5).
- [AIHedged Bybit Tick Data](https://huggingface.co/datasets/VerticalIntelligence/aihedged-trading-datasets).
- [Hyperliquid: минимальный ордер](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/error-responses), [lot step](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/tick-and-lot-size), [комиссии](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees), [funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding).
