"""
Claude Agent SDK 기반 채팅 (Pro 요금제 사용 — 별도 API 키 불필요).

- 인증: 사용자가 `claude` CLI에 로그인되어 있으면 SDK가 ~/.claude/ 토큰을 그대로 사용
- 기존 agent.py(Ollama)와 완전히 분리 — 이 파일을 삭제하면 Claude 백엔드 제거됨
"""

import asyncio
import fcntl
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import AsyncGenerator

from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock

from quant_tools import quant_mcp, ALLOWED_TOOL_NAMES

SYSTEM_PROMPT = (
    "너는 한국어로 답변하는 주식/퀀트 분석 어시스턴트다. "
    "반드시 도구를 사용해 실제 데이터를 가져온 뒤 구체적인 수치와 함께 답하라. "
    "추측이나 일반론을 답변하지 말고, 도구가 반환한 숫자를 인용해라. "
    "여러 종목 비교/스크리닝은 compare_stocks, momentum_rank, "
    "screen_quality_oversold, correlation, compare_strategies 같은 퀀트 도구를 적극 활용해라."
)


def build_options(model: str = "sonnet", max_turns: int = 32) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={"quant": quant_mcp},
        allowed_tools=ALLOWED_TOOL_NAMES,
        # 웹검색 폭주로 브리핑이 수십 분 지연·타임아웃되는 사례 방지 —
        # 검증은 quant 도구로만 하면 충분하다
        disallowed_tools=["WebSearch", "WebFetch"],
        model=model,
        permission_mode="bypassPermissions",  # 화이트리스트로만 도구 노출하므로 안전
        max_turns=max_turns,  # 기본 32 — 도구 폭식 스크립트는 더 낮게 지정
    )


# ── 사용량 한도 감지·전파 ────────────────────────────────────────────────────
# 한도 도달 시: 재시도 금지 + 마커 기록 → 이후 스케줄 작업들이 마커를 보고 건너뜀.
# 알림은 항상 개인 브리핑 봇으로만 (공개 채널 노출 금지).

USAGE_MARKER = Path("/tmp/stock-claude-usage-limit")

# 2026-07-21: OAuth 토큰 무효화로 "Failed to authenticate. API Error: 401 ..." 텍스트가
#             정상 본문처럼 스트림에 실려 와 국내 브리핑이 구독자에게 발송된 사고.
# 2026-07-27: 반대 방향 오진 발생 — 모델이 도구 실패를 설명하며 'rate limit' 같은 표현을
#             본문에 쓴 것을 실제 한도로 오판해 2시간 스킵 마커가 찍히고, 그 결과
#             크립토 브리핑(06:30)이 조용히 건너뛰어졌다.
# → 단순 단어 포함이 아니라 '오류 페이로드의 구조적 시그니처 + 짧은 길이'로 판정한다.
#   정상 본문은 길고 섹션 마커를 갖는 반면, 오류 응답은 짧고 정형화돼 있다.

_ERR_MAX_LEN = 600          # 이보다 길면 정상 본문으로 간주 (오류 페이로드는 짧다)
_CONTENT_MARKERS = ("📌", "📅", "🪙", "📊", "🔥", "⭐", "🚀", "💬", "🏷️", "━")

# 진짜 사용량 한도 응답에만 나타나는 문구
_USAGE_SIGS = re.compile(
    r"usage limit reached"
    r"|claude ai usage limit"
    r"|rate_limit_error"
    r"|rate limit exceeded"
    r"|limit will reset at"
    r"|사용량 한도에 도달",
    re.I,
)

# 진짜 API/인증 오류 응답에만 나타나는 문구
_API_ERR_SIGS = re.compile(
    r"^\s*failed to authenticate"
    r"|api error:\s*\d{3}"
    r"|\"type\"\s*:\s*\"(authentication_error|rate_limit_error|permission_error"
    r"|invalid_request_error|api_error|overloaded_error)\""
    r"|invalid authentication credentials"
    r"|invalid x-api-key"
    r"|invalid api key"
    r"|oauth (?:access )?token (?:has )?expired"
    r"|oauth access to this resource",
    re.I,
)


class GenerationError(RuntimeError):
    """모델 호출이 정상 본문이 아닌 API/인증 오류 텍스트를 반환함 — 절대 발행 금지."""


class UsageLimitError(GenerationError):
    """Claude 사용량 한도 도달 — 재시도해도 소용없는 실패."""


def _looks_like_content(text: str) -> bool:
    """정상 생성 본문으로 보이는지 — 길거나 섹션 마커를 포함하면 본문."""
    if len(text) > _ERR_MAX_LEN:
        return True
    return any(m in text for m in _CONTENT_MARKERS)


def is_usage_limit_text(text: str) -> bool:
    """실제 사용량 한도 응답 여부. 본문에서 단순 언급된 경우는 False."""
    if not text or not text.strip():
        return False
    if _looks_like_content(text):
        return False
    return bool(_USAGE_SIGS.search(text))


def is_bad_generation_text(text: str) -> bool:
    """사용량 한도든 API/인증 오류든, 정상 본문이 아닌 오류 텍스트 여부."""
    if not text or not text.strip():
        return False
    if _looks_like_content(text):
        return False
    return bool(_USAGE_SIGS.search(text) or _API_ERR_SIGS.search(text))


# 2026-08-02: 시세 도구가 전부 실패하자 모델이 본문 대신
#   "죄송합니다… 데이터 조회 도구들이 모두 실패하고 있습니다 … 어떻게 진행할까요?"
#   라는 안내문을 냈고, 그게 그대로 구독자 채널에 발송됐다.
#   → 모델이 '작성 거부/도구 실패 보고'를 한 경우도 발행 금지 대상으로 잡는다.
_REFUSAL_PAT = re.compile(
    r"죄송합니다"
    r"|작성할 수 없"
    r"|조회 도구가 (?:모두 )?실패"
    r"|도구들이 모두 실패"
    r"|데이터 조회 도구"
    r"|어떻게 진행할까요"
    r"|다시 시도해\s?주세요"
    r"|수동 데이터 제공",
    # '조회 불가' 단독은 여기서 빼고 아래 자리표시자 카운트로 처리한다 —
    # 코인 하나 RSI가 안 잡혔다고 브리핑 전체를 막으면 구독자가 아무것도 못 받는다.
    re.I,
)


# 2026-08-02 추가 사고: 구조는 멀쩡한데 데이터만 비어, 모델이 본문 끝에
#   "※ 도구 오류로 실시간 응답 불가 … 발행 전 수동으로 보완하시길 권장드립니다" 라는
#   운영자용 안내를 붙인 브리핑이 그대로 나갔다. 이런 메타 코멘트는 구독자용 콘텐츠가 아니다.
_OPERATOR_NOTE_PAT = re.compile(
    r"발행 전"
    r"|수동으로 보완"
    r"|권장드립니다"
    r"|도구 오류로"
    r"|응답 불가"
    r"|추측으로 (?:작성|수치)",
    re.I,
)

# 데이터가 광범위하게 빠진 상태 — 자리표시자가 여러 번 등장하면 발행하지 않는다.
_PLACEHOLDER_PAT = re.compile(
    r"집계 불가|조회 불가|확인 불가|데이터 없음|수집 실패"
    r"|미집계|채널 기준\)"            # 2026-08-18: 시세 실패 시 모델이 쓰던 표현
    r"|시세 조회 일시 실패",
    re.I,
)
_PLACEHOLDER_LIMIT = 3


def is_refusal_text(text: str) -> bool:
    """모델이 본문 대신 실패 안내·작성 거부를 낸 경우."""
    return bool(text) and bool(_REFUSAL_PAT.search(text))


def is_operator_note_text(text: str) -> bool:
    """구독자가 아니라 운영자에게 말하는 메타 코멘트가 섞인 경우."""
    return bool(text) and bool(_OPERATOR_NOTE_PAT.search(text))


def count_placeholders(text: str) -> int:
    """'집계 불가' 류 자리표시자 개수 — 데이터 광범위 결손 판단용."""
    return len(_PLACEHOLDER_PAT.findall(text or ""))


def check_generation_text(text: str, require_markers: tuple = (), min_markers: int = 2) -> None:
    """정상 본문이 아니면 적절한 예외를 던진다.

    require_markers 를 주면 해당 섹션 마커가 min_markers 개 이상 있어야 정상으로 본다
    (구조가 무너진 응답이 그대로 발행되는 것을 막는 최후 방어선).

    호출부는 반드시 UsageLimitError를 먼저 catch(2시간 스킵 마커 기록)하고,
    그다음 GenerationError를 catch(발행 금지 + 오너 알림)해야 한다."""
    if not text or not text.strip():
        raise GenerationError("빈 응답")
    if is_usage_limit_text(text):
        raise UsageLimitError(text.strip()[:150])
    if is_bad_generation_text(text):
        raise GenerationError(text.strip()[:150])
    if is_refusal_text(text):
        raise GenerationError(f"모델이 본문 대신 실패 안내를 반환: {text.strip()[:150]}")
    if is_operator_note_text(text):
        raise GenerationError(f"운영자용 메타 코멘트 포함(구독자용 아님): {text.strip()[:150]}")
    n_ph = count_placeholders(text)
    if n_ph >= _PLACEHOLDER_LIMIT:
        raise GenerationError(f"데이터 결손 과다(자리표시자 {n_ph}개) — 발행 보류")
    if require_markers:
        hit = sum(1 for m in require_markers if m in text)
        if hit < min_markers:
            raise GenerationError(
                f"본문 구조 붕괴(섹션 마커 {hit}/{min_markers}): {text.strip()[:150]}")


def mark_usage_limit() -> None:
    try:
        USAGE_MARKER.write_text(str(time.time()))
    except Exception:
        pass


def usage_limit_active(max_age_sec: int = 7200) -> bool:
    """최근 2시간 내 한도 마커가 찍혔으면 True — 이번 회차 생성을 건너뛴다."""
    try:
        return time.time() - float(USAGE_MARKER.read_text().strip()) < max_age_sec
    except Exception:
        return False


def notify_owner(msg: str) -> None:
    """개인 브리핑 봇으로만 알림. 실패해도 예외 전파하지 않음."""
    import requests
    token = os.environ.get("BRIEFING_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID")
    if not token or not chat_id:
        return
    for cid in chat_id.split(","):
        if not cid.strip():
            continue
        try:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": cid.strip(), "text": msg},
                timeout=10,
            )
        except Exception as e:
            print(f"  ⚠️ 오너 알림 실패: {e}", file=sys.stderr)


def report_usage_limit(job_label: str) -> None:
    """한도 도달 처리: 마커 기록 + 개인 봇 1회 알림 (마커가 이미 신선하면 중복 알림 생략)."""
    already = usage_limit_active()
    mark_usage_limit()
    if not already:
        notify_owner(
            f"🚦 클로드 사용량 한도 도달 ({job_label})\n"
            f"앞으로 2시간 동안 예약된 생성 작업을 자동으로 건너뜁니다.\n"
            f"한도 리셋 후 명령어로 수동 재생성할 수 있습니다."
        )


def report_generation_error(job_label: str, detail: str = "") -> None:
    """사용량 한도가 아닌 API/인증 오류 등 — 발행은 절대 하지 않고 개인 봇으로만 알림.
    보통 몇 분 내 자체 회복되는 OAuth 토큰 이슈라 스킵 마커는 두지 않는다."""
    notify_owner(
        f"⚠️ 생성 실패 — API/인증 오류로 추정 ({job_label})\n"
        f"공개 발송은 건너뛰었습니다. 잠시 후 명령어로 재시도해보세요.\n"
        f"상세: {detail[:150]}"
    )


@contextmanager
def generation_lock(timeout_sec: int = 1800, poll_sec: int = 15):
    """전 프로세스 공용 생성 락 — 브리핑·리포트가 겹쳐 돌며 서로 지연시키고
    사용량을 몰아 쓰는 것을 방지. 선행 작업이 끝날 때까지 대기 후 진입."""
    lock_file = open("/tmp/stock-claude-gen.lock", "w")
    deadline = time.time() + timeout_sec
    while True:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.time() > deadline:
                lock_file.close()
                raise TimeoutError(f"생성 락 대기 {timeout_sec}s 초과 — 선행 작업이 끝나지 않음")
            time.sleep(poll_sec)
    try:
        yield
    finally:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
        except Exception:
            pass
        lock_file.close()


def recent_openings(blog_dir, n: int = 3) -> list[str]:
    """최근 초안들의 본문 첫 문장 수집 — 매일 비슷한 오프닝("오늘 장은 한마디로...")
    반복을 막기 위해 프롬프트에 '이 패턴 피하라'고 보여줄 재료."""
    import re
    from pathlib import Path
    try:
        files = sorted(Path(blog_dir).glob("**/*.txt"))[-n:]
    except Exception:
        return []
    outs = []
    for p in files:
        try:
            lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception:
            continue
        for l in lines[1:12]:
            # 제목·구분선·섹션 헤더·태그 줄 건너뛰고 첫 산문 문장만
            if re.match(r"^[📌📅🪙✍━#⭐🔥📊💬🏷⚠\[\-•>]", l) or len(l) < 15:
                continue
            outs.append(l[:100])
            break
    return outs


def start_watchdog(seconds: int, describe: str, notify=None):
    """이벤트 루프가 멈추거나 asyncio 취소가 삼켜져도 확실히 동작하는 프로세스 데드라인.

    asyncio.wait_for는 SDK 내부에서 취소가 흡수되면 무력화될 수 있어(2026-07-10 좀비 사례),
    별도 스레드 타이머로 최후의 강제 종료를 보장한다. 정상 종료 시엔 데몬 스레드라 그냥 소멸.
    """
    import os
    import sys
    import threading

    def _die():
        print(f"❌ 워치독 발동({seconds}s): {describe} — 프로세스 강제 종료", file=sys.stderr, flush=True)
        try:
            if notify:
                notify()
        except Exception:
            pass
        os._exit(1)

    t = threading.Timer(seconds, _die)
    t.daemon = True
    t.start()
    return t


async def stream_chat(message: str, model: str = "sonnet") -> AsyncGenerator[dict, None]:
    """
    Claude Pro로 메시지 처리 → 토큰을 yield.
    yield 형태:
      {"type": "tool_use", "name": "..."}     — 도구 호출 시작
      {"type": "token", "content": "..."}     — 텍스트 청크
      {"type": "done"}                        — 종료
      {"type": "error", "message": "..."}     — 오류
    """
    options = build_options(model)
    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(message)

            # CLI 스트림이 멈추면(한도·네트워크) 요청이 영원히 매달림 → 메시지 간 idle 제한
            stream = client.receive_response().__aiter__()
            while True:
                try:
                    msg = await asyncio.wait_for(stream.__anext__(), timeout=240)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    yield {"type": "error", "message": "응답 스트림이 4분간 멈춰 중단했습니다. 다시 시도해주세요."}
                    return
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        # 텍스트 블록
                        if isinstance(block, TextBlock):
                            text = block.text
                            if text:
                                # 단어 단위 작은 청크로 나눠서 SSE에 자연스럽게
                                for word in text.split(" "):
                                    yield {"type": "token", "content": word + " "}
                                    await asyncio.sleep(0.005)
                        # 도구 호출 알림
                        elif hasattr(block, "name") and hasattr(block, "input"):
                            yield {"type": "tool_use", "name": getattr(block, "name", "?")}
        yield {"type": "done"}
    except Exception as e:
        yield {"type": "error", "message": str(e)}
