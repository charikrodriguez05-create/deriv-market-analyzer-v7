import pandas as pd


def explain_market_state(latest):
    """
    Interpretación educativa de indicadores técnicos.
    No genera recomendaciones de inversión ni predice resultados.
    """

    observations = []
    positive = 0
    negative = 0
    neutral = 0
    available = 0

    def get_value(column):
        try:
            value = float(latest[column])
            return value if pd.notna(value) else None
        except (KeyError, TypeError, ValueError):
            return None

    close = get_value("Close")
    sma_5 = get_value("SMA_5")
    sma_10 = get_value("SMA_10")
    rsi = get_value("RSI")
    macd = get_value("MACD")
    signal = get_value("Signal")

    # 1. Medias móviles
    if close is not None and sma_5 is not None and sma_10 is not None:
        available += 1

        if close > sma_5 > sma_10:
            positive += 1
            observations.append(
                "Las medias móviles muestran una condición alcista."
            )
        elif close < sma_5 < sma_10:
            negative += 1
            observations.append(
                "Las medias móviles muestran una condición bajista."
            )
        else:
            neutral += 1
            observations.append(
                "Las medias móviles muestran una condición mixta."
            )

    # 2. RSI
    if rsi is not None:
        available += 1

        neutral += 1

        if rsi >= 70:
            observations.append(
                "El RSI está en una zona tradicionalmente considerada alta."
            )
        elif rsi <= 30:
            observations.append(
                "El RSI está en una zona tradicionalmente considerada baja."
            )
        else:
            observations.append(
                "El RSI está en un rango intermedio."
            )

    # 3. MACD
    if macd is not None and signal is not None:
        available += 1

        if macd > signal:
            positive += 1
            observations.append(
                "El MACD está por encima de su línea de señal."
            )
        elif macd < signal:
            negative += 1
            observations.append(
                "El MACD está por debajo de su línea de señal."
            )
        else:
            neutral += 1
            observations.append(
                "El MACD coincide con su línea de señal."
            )

    # 4. Clasificación general
    if available < 2:
        classification = "Información insuficiente"
        explanation = (
            "Se necesitan al menos dos grupos de indicadores disponibles."
        )
    elif positive > negative:
        classification = "Condiciones alcistas"
        explanation = (
            "Hay más indicadores con lecturas positivas que negativas."
        )
    elif negative > positive:
        classification = "Condiciones bajistas"
        explanation = (
            "Hay más indicadores con lecturas negativas que positivas."
        )
    else:
        classification = "Condiciones mixtas"
        explanation = (
            "Los indicadores no muestran una dirección predominante."
        )

    if not observations:
        observations.append(
            "No hay suficientes indicadores disponibles para interpretar."
        )

    return {
        "observations": observations,
        "classification": classification,
        "explanation": explanation,
        "positive_count": positive,
        "negative_count": negative,
        "neutral_count": neutral,
        "available_count": available,
        "disclaimer": (
            "Esta clasificación es educativa y experimental. "
            "Los indicadores pueden contradecirse y no garantizan "
            "resultados futuros. No constituye una recomendación "
            "de inversión."
        )
    }
