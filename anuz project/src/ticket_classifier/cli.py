from __future__ import annotations

import argparse
import json

from ticket_classifier.predict import predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a customer support message")
    parser.add_argument("message", help="Support message text")
    parser.add_argument("--llm", action="store_true", help="Enable LLM fallback")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON")
    args = parser.parse_args()
    result = predict(args.message, use_llm_fallback=args.llm)
    if args.as_json:
        print(
            json.dumps(
                {
                    "category": result.category,
                    "confidence": result.confidence,
                    "source": result.source,
                    "probabilities": result.probabilities,
                },
                indent=2,
            )
        )
        return
    print(result.category)


if __name__ == "__main__":
    main()
