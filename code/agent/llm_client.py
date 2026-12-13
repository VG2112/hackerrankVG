"""Optional LLM/VLM client with caching and fallback."""
import os
import json
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass
import hashlib
import time

CACHE_DIR = Path(__file__).parent.parent.parent / "cache" / "llm"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class LLMResult:
    success: bool
    response: str
    model: str
    error: Optional[str] = None
    cached: bool = False


class LLMClient:
    """Client with optional LLM and pure Python fallback."""

    def __init__(self, gemini_api_key: Optional[str] = None, use_llm: bool = True):
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self.use_llm = use_llm and self.gemini_api_key is not None
        self.cache_dir = CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, prompt: str) -> str:
        """Generate cache key from prompt."""
        return hashlib.sha256(prompt.encode()).hexdigest()

    def _read_cache(self, key: str) -> Optional[Dict]:
        """Read from cache."""
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except:
                pass
        return None

    def _write_cache(self, key: str, result: Dict):
        """Write to cache."""
        cache_file = self.cache_dir / f"{key}.json"
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(result, f)

    def get_gemini_response(self, prompt: str) -> Optional[str]:
        """Get response from Gemini API (free tier)."""
        if not self.gemini_api_key:
            return None

        try:
            import requests
            url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"
            headers = {"Content-Type": "application/json"}
            data = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}]
            }
            params = {"key": self.gemini_api_key}

            start_time = time.time()
            response = requests.post(url, headers=headers, json=data, params=params, timeout=30)
            response_time = time.time() - start_time

            if response.status_code == 200:
                result = response.json()
                text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return text
            else:
                print(f"Gemini API error: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            print(f"Gemini API exception: {e}")
            return None

    def generate_creative_recommendation(
        self,
        ad_data: Dict[str, Any],
        performance: Dict[str, Any],
        ab_test_finding: Optional[str] = None
    ) -> LLMResult:
        """Generate creative recommendation using LLM or fallback."""

        cache_input = f"creative_rec:{ad_data.get('ad_variant_id', '')}:{ad_data.get('medium_path', '')}:{performance.get('primary_metric_value', '')}"
        cache_key = self._cache_key(cache_input)

        cached = self._read_cache(cache_key)
        if cached:
            return LLMResult(**cached, cached=True)

        if not self.use_llm:
            # Pure Python fallback
            result = self._generate_fallback_creative(ad_data, performance, ab_test_finding)
            cache_result = {
                "success": True,
                "response": result,
                "model": "fallback",
                "error": None,
                "cached": False
            }
            self._write_cache(cache_key, cache_result)
            return LLMResult(**cache_result)

        # Try Gemini
        prompt = self._build_creative_prompt(ad_data, performance, ab_test_finding)
        text = self.get_gemini_response(prompt)

        if text:
            cache_result = {
                "success": True,
                "response": text,
                "model": "gemini-pro",
                "error": None,
                "cached": False
            }
            self._write_cache(cache_key, cache_result)
            return LLMResult(**cache_result)

        # Fallback on error
        result = self._generate_fallback_creative(ad_data, performance, ab_test_finding)
        cache_result = {
            "success": True,
            "response": result,
            "model": "fallback",
            "error": "Gemini API failed",
            "cached": False
        }
        self._write_cache(cache_key, cache_result)
        return LLMResult(**cache_result)

    def _build_creative_prompt(
        self,
        ad_data: Dict[str, Any],
        performance: Dict[str, Any],
        ab_test_finding: Optional[str]
    ) -> str:
        """Build prompt for creative recommendation."""
        prompt = f"""
Analyze this ad data and provide a creative recommendation.

Ad ID: {ad_data.get('ad_variant_id', 'unknown')}
Campaign: {ad_data.get('campaign_id', 'unknown')}
Media: {ad_data.get('media_path', 'none')}
Copy: {ad_data.get('ad_copy', 'none')[:200] if ad_data.get('ad_copy') else 'none'}
CTA: {ad_data.get('cta', 'none')}

Performance:
- Primary metric: {performance.get('primary_metric_name', 'N/A')} = {performance.get('primary_metric_value', 'N/A')}
- Secondary metric: {performance.get('secondary_metric_name', 'N/A')} = {performance.get('secondary_metric_value', 'N/A')}
- Meets limit: {performance.get('secondary_meets_limit', 'N/A')}

A/B Test Finding: {ab_test_finding or 'None'}

Recommend: Keep, Edit, or Test this creative. Be specific about what element to change.
Return JSON: {{"element": "...", "proposed_change": "...", "reason": "..."}}
"""
        return prompt

    def _generate_fallback_creative(
        self,
        ad_data: Dict[str, Any],
        performance: Dict[str, Any],
        ab_test_finding: Optional[str]
    ) -> str:
        """Generate creative recommendation without LLM."""

        media_path = ad_data.get('media_path', '')
        primary = performance.get('primary_metric_value', 0)
        secondary = performance.get('secondary_metric_value', 100)
        limit = performance.get('secondary_limit', 100)

        # Determine element based on media type
        if media_path.endswith('.mp4') or media_path.endswith('.mov'):
            element = "video content"
            if 'opening' in media_path.lower() or 'pickup' in media_path.lower():
                element = "video opening"
        elif media_path.endswith('.jpg') or media_path.endswith('.png'):
            element = "image composition"
        else:
            element = "ad copy"

        # Build recommendation
        if ab_test_finding:
            recommendation = f"Based on A/B test: {ab_test_finding[:100]}"
        elif secondary <= limit * 0.8 and primary < 5:
            recommendation = f"Image/video performs well on {element}. Consider testing alternative messaging."
        elif secondary > limit:
            recommendation = f"{element} exceeds secondary limit. Consider test with modified creative."
        else:
            recommendation = f"{element} shows acceptable performance. Monitor and iterate."

        return json.dumps({
            "element": element,
            "proposed_change": recommendation,
            "reason": f"Primary={primary:.2f}, Secondary={secondary:.2f} (limit {limit}%)"
        })

    def generate_rationale(
        self,
        allocations: list,
        budget: float,
        objective: str,
        constraint_checks: Dict[str, Any]
    ) -> LLMResult:
        """Generate human-readable rationale."""

        if not self.use_llm:
            # Pure Python fallback
            total_allocated = sum(a['allocation_usd'] for a in allocations)
            unallocated = budget - total_allocated

            lines = [f"Budget analysis for {objective}:"]
            for a in allocations:
                lines.append(f"  - {a['ad_variant_id']} in {a['scope']['scope_id']}: ${a['allocation_usd']:.2f}")
            if unallocated > 0:
                lines.append(f"Unallocated: ${unallocated:.2f} (no eligible options meeting constraints)")
            else:
                lines.append("Full budget allocated.")

            cache_key = self._cache_key(str(allocations) + str(budget))
            result = "\n".join(lines)

            cache_result = {
                "success": True,
                "response": result,
                "model": "fallback",
                "error": None,
                "cached": False
            }
            self._write_cache(cache_key, cache_result)
            return LLMResult(**cache_result)

        # Try Gemini for better rationale
        prompt = self._build_rationale_prompt(allocations, budget, objective, constraint_checks)
        text = self.get_gemini_response(prompt)

        if text:
            cache_key = self._cache_key(str(allocations) + str(budget))
            cache_result = {
                "success": True,
                "response": text,
                "model": "gemini-pro",
                "error": None,
                "cached": False
            }
            self._write_cache(cache_key, cache_result)
            return LLMResult(**cache_result)

        # Fallback
        total_allocated = sum(a['allocation_usd'] for a in allocations)
        unallocated = budget - total_allocated

        lines = [f"Budget allocated: ${total_allocated:.2f} of ${budget:.2f}."]
        if unallocated > 0:
            lines.append(f"Unallocated: ${unallocated:.2f}")

        cache_key = self._cache_key(str(allocations) + str(budget))
        result = "\n".join(lines)
        cache_result = {
            "success": True,
            "response": result,
            "model": "fallback",
            "error": "Gemini failed, using fallback",
            "cached": False
        }
        self._write_cache(cache_key, cache_result)
        return LLMResult(**cache_result)

    def _build_rationale_prompt(
        self,
        allocations: list,
        budget: float,
        objective: str,
        constraint_checks: Dict[str, Any]
    ) -> str:
        """Build prompt for rationale generation."""
        prompt = f"""
Generate a brief rationale for this marketing allocation decision.

Objective: {objective}
Budget: ${budget:.2f}
Allocations: {json.dumps(allocations, indent=2)}
Constraint checks: {json.dumps(constraint_checks, indent=2)}

Write a 1-2 sentence rationale explaining the logic.
"""
        return prompt