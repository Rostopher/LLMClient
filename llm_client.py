#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LLM客户端基类

提供异步LLM调用、自动重试、元数据日志记录和Token使用量追踪功能
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, Union, List, AsyncGenerator
from dataclasses import dataclass, replace

# 尝试导入OpenAI库
try:
    from openai import AsyncOpenAI, APIConnectionError, APIError
    openai_available = True
except ImportError:
    print("警告: 未安装openai库，请使用 'pip install openai' 安装")
    openai_available = False

from .llm_runtime_config import LLMRuntimeConfig, overlay_runtime_config, resolve_runtime_config, get_default_api
from .llm_error_classifier import LLMErrorClassification, classify_llm_error
from .token_usage_tracker import TokenUsageTracker, TokenUsage, get_global_task_token_file


_STREAM_FINISH_REASONS = {"stop", "end", "length", "tool_calls", "function_call"}
_INVALID_STREAM_FINISH_REASON = "invalid"
_INVALID_STREAM_FINISH_ERROR = "incomplete_stream: unsuccessful finish_reason"


def _normalize_stream_finish_reason(reason: Any) -> Optional[str]:
    if reason is None:
        return None
    if isinstance(reason, str) and reason in _STREAM_FINISH_REASONS:
        return reason
    return _INVALID_STREAM_FINISH_REASON


def _stream_prompt_fields(prompt, messages):
    multipart = False
    image_count = 0
    for message in messages or ():
        parts = message.get("content")
        if isinstance(parts, list):
            multipart = True
            image_count += sum(
                isinstance(part, dict) and part.get("type") == "image_url" for part in parts
            )

    last_content = messages[-1].get("content") if messages else None
    preview = ""
    if isinstance(last_content, str):
        preview = last_content[:200]
    elif isinstance(last_content, list):
        for part in last_content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    preview += text[:200 - len(preview)]
            if len(preview) == 200:
                break

    if not multipart:
        preview = prompt or preview
    fields = {"prompt": preview, "prompt_length": len(preview)}
    if multipart:
        fields.update(has_image=bool(image_count), image_count=image_count)
    return fields


def _classify_stream_error(error, call_record):
    classification = classify_llm_error(error)
    if call_record.get("has_image"):
        # Provider validation errors can echo the request body, including image bytes.
        classification = replace(
            classification,
            message="Provider/transport error (image request details omitted)",
            provider_error_type=None,
            response_body=None,
        )
    return classification


@dataclass
class LLMResponse:
    """LLM响应数据类"""
    success: bool
    content: str
    usage: Optional[TokenUsage] = None
    cost: Optional[Dict[str, float]] = None
    error: Optional[str] = None
    call_id: Optional[str] = None
    duration_ms: Optional[int] = None
    error_classification: Optional[Dict[str, Any]] = None
    fallback_used: bool = False
    fallback_from: Optional[str] = None
    fallback_reason: Optional[str] = None


class LLMClient:
    """
    LLM客户端基类
    
    特性：
    - 异步调用大模型API
    - 自动重试机制（指数退避）
    - 完整的元数据日志记录（每次调用都有唯一ID）
    - Token使用量和成本追踪
    - 空响应检测
    - 支持多供应商配置
    """

    # 默认沿用错误分类的 fallback_eligible。启用 fallback_on_failure 的
    # profile 还可在重试耗尽或收到其他上游拒绝时切换供应商。
    _API_KEY_FALLBACK_PROFILES = {
        "opencode_go_deepseek_pro": "deepseek_official_chat",
        "opencode_go_deepseek_flash": "deepseek_official_flash",
        "deepseek_official_flash": "magua_deepseek_flash",
        "deepseek_official_flash_vision": "magua_deepseek_flash",
        "magua_swe2": "deepseek_official_flash_low",
        "magua_colab": "deepseek_translation_fallback",
        "magua_colab_with_fallback": "deepseek_official_flash_low",
    }
    
    def __init__(
        self, 
        api_name: Optional[str] = None,
        log_file: Optional[str] = None,
        enable_tracking: bool = True,
        runtime_config: Optional[LLMRuntimeConfig] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_retries: Optional[int] = None,
        retry_base_delay: Optional[float] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        config_file: Optional[str] = None,
        env_file: Optional[str] = None,
        protocol: Optional[str] = None,
        provider: Optional[str] = None,
        family: Optional[str] = None,
        max_concurrent: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
        backend: Optional[str] = None,
    ):
        """
        初始化LLM客户端
        
        Args:
            api_name: API名称，如果为None则使用默认API（在llm_config.py中配置）
            log_file: 调用日志文件路径（.jsonl格式），如果为None则使用默认路径
            enable_tracking: 是否启用Token使用量追踪和日志记录
        """
        if not openai_available:
            raise ImportError("未安装openai库，无法初始化客户端")

        if runtime_config is not None and (api_name is None or api_name == runtime_config.api_name):
            runtime_config = overlay_runtime_config(
                runtime_config,
                default_model=model,
                temperature=temperature,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                api_url=base_url,
                api_key=api_key,
                log_file=log_file,
                protocol=protocol,
                provider=provider,
                family=family,
                max_concurrent=max_concurrent,
                extra_body=extra_body,
                reasoning_effort=reasoning_effort,
                backend=backend,
            )
        else:
            runtime_config = resolve_runtime_config(
                api_name=api_name or get_default_api(),
                config_file=config_file,
                env_file=env_file,
                model=model,
                temperature=temperature,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                base_url=base_url,
                api_key=api_key,
                api_key_env=api_key_env,
                log_file=log_file,
                max_concurrent=max_concurrent,
                extra_body=extra_body,
                reasoning_effort=reasoning_effort,
                protocol=protocol,
                provider=provider,
                family=family,
                backend=backend,
            )

        if runtime_config.protocol not in {"openai_chat", "openai_responses"}:
            raise ValueError(
                f"LLMClient 只支持 openai_chat/openai_responses，"
                f"profile '{runtime_config.api_name}' 使用的是 {runtime_config.protocol}"
            )
        if runtime_config.backend not in {"native", "ppai"}:
            raise ValueError(
                f"LLMClient 只支持 backend native/ppai，"
                f"profile '{runtime_config.api_name}' 配置的是 {runtime_config.backend!r}"
            )

        self.runtime_config = runtime_config
        self._config_file = config_file
        self._env_file = env_file
        self.api_name = runtime_config.api_name
        self.config = runtime_config.to_legacy_dict()
        
        # 提取配置信息
        self.provider = runtime_config.provider
        self.family = runtime_config.family
        self.protocol = runtime_config.protocol
        self.default_model = runtime_config.default_model
        self.default_temperature = runtime_config.temperature
        self.max_retries = runtime_config.max_retries
        self.retry_base_delay = runtime_config.retry_base_delay
        self.max_concurrent = runtime_config.max_concurrent
        self.extra_body = runtime_config.extra_body
        self.reasoning_effort = runtime_config.reasoning_effort
        self.fallback_on_failure = runtime_config.fallback_on_failure
        self.backend = runtime_config.backend
        self.vision = getattr(runtime_config, 'vision', False)
        self.force_stream = getattr(runtime_config, 'force_stream', False)
        self.model_aliases = getattr(runtime_config, 'model_aliases', None) or {}
        
        # 获取API密钥
        resolved_api_key = runtime_config.api_key
        if not resolved_api_key:
            raise ValueError(f"缺少API密钥，请为 profile {self.api_name} 配置 api_key")
        
        # 初始化异步客户端
        # 备援和后台预译都由本层控制重试预算，避免叠加 SDK 的重试。
        sdk_options = (
            {"max_retries": 0}
            if self.fallback_on_failure or self.api_name in {"magua_swe2_pretranslate", "deepseek_translation_fallback"}
            else {}
        )
        if self.runtime_config.timeout is not None:
            sdk_options["timeout"] = self.runtime_config.timeout
        self.client = AsyncOpenAI(
            api_key=resolved_api_key,
            base_url=runtime_config.api_url,
            **sdk_options,
        )
        
        # 初始化追踪器
        self.enable_tracking = enable_tracking
        if self.enable_tracking:
            global_token_file = get_global_task_token_file()
            effective_log_file = (
                runtime_config.log_file
                or global_token_file
                or f"logs/llm_activity_{self.api_name}.jsonl"
            )
            self.tracker = TokenUsageTracker(log_file=effective_log_file)
        else:
            self.tracker = None
        
        print(f"✅ LLMClient 初始化成功:")
        print(f"   - Profile: {self.api_name}")
        print(f"   - Provider: {self.provider}")
        print(f"   - Protocol: {self.protocol}")
        print(f"   - Backend: {self.backend}")
        print(f"   - Default Model: {self.default_model}")
        print(f"   - Tracking: {'Enabled' if enable_tracking else 'Disabled'}")
    
    @classmethod
    def from_profile(cls, profile_name: str, **kwargs) -> "LLMClient":
        """Create a client from a runtime profile name."""
        return cls(api_name=profile_name, **kwargs)

    @classmethod
    def from_stage(cls, stage_name: str, fallback_api: Optional[str] = None, **kwargs) -> "LLMClient":
        """根据 stage routing 配置创建客户端"""
        from .stage_routing import get_route_for_stage
        route = get_route_for_stage(stage_name, default=fallback_api)
        api_name = route.get("api_name") or fallback_api
        model = route.get("model")
        temperature = route.get("temperature")
        return cls(api_name=api_name, model=model, temperature=temperature, **kwargs)
    
    def _resolve_model_name(self, model: Optional[str]) -> str:
        """解析最终请求的模型名，并套用 profile 级 model_aliases 映射。

        fallback 场景下调用方会把原供应商的模型名透传过来（如
        deepseek-v4-flash），目标网关可能使用不同的模型 ID，
        由 profile 的 model_aliases 负责翻译。
        """
        name = model or self.default_model
        aliases = getattr(self, "model_aliases", None) or {}
        return aliases.get(name, name)

    def _apply_thinking_kwargs(
        self,
        create_kwargs: Dict[str, Any],
        extra_body: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        """合并思考模式参数到 create_kwargs（仅 openai_chat 协议）。

        DeepSeek 思考模式：extra_body={"thinking": {"type": "enabled/disabled"}}
        控制开关，reasoning_effort（low/high/max）控制思考强度；思考模式下
        temperature 等采样参数被服务端忽略。profile 级配置为默认，调用级参数覆盖。
        """
        if self.protocol != "openai_chat":
            return
        effort = reasoning_effort or self.reasoning_effort
        if effort:
            create_kwargs["reasoning_effort"] = effort
        body = dict(self.extra_body or {})
        if extra_body:
            body.update(extra_body)
        if body:
            create_kwargs["extra_body"] = body

    def _generate_call_id(self) -> str:
        """生成唯一的调用ID（16位哈希）

        格式保持为 `call_<16 hex>`，以兼容现有日志前缀 `call_`。
        如果需要兼容历史的8位ID，旧的日志仍然保留在 logs/ 中，不受本方法影响。
        """
        return f"call_{uuid.uuid4().hex[:16]}"
    
    def _get_current_timestamp(self) -> str:
        """获取当前时间戳（ISO 8601格式）"""
        return datetime.utcnow().isoformat() + 'Z'

    def _fallback_profile_for_error(
        self, classification: LLMErrorClassification, *, retries: int = 0
    ) -> Optional[str]:
        """返回当前 profile 对应的 fallback profile；不可 fallback 的错误返回 None。"""
        fallback_profile = self._API_KEY_FALLBACK_PROFILES.get(self.api_name)
        if not getattr(self, "fallback_on_failure", False):
            return fallback_profile if classification.fallback_eligible else None

        # Some compatible gateways report a provider overload as a 400/422.
        if classification.status_code in {400, 422} and classification.kind != "provider_queue_timeout":
            return None
        if classification.retryable:
            return fallback_profile if retries >= self.max_retries else None
        if classification.fallback_eligible or classification.kind in {
            "permission_denied", "not_found", "api_error",
        }:
            return fallback_profile
        return None

    def _fallback_log_file(self) -> Optional[str]:
        if self.tracker:
            return self.tracker.log_file
        return self.runtime_config.log_file

    def _build_fallback_client(self, profile_name: str) -> "LLMClient":
        """创建 fallback profile 客户端，不继承原供应商的 endpoint/key。"""
        retry_options = {}
        if not getattr(self, "fallback_on_failure", False):
            retry_options = {
                "max_retries": self.max_retries,
                "retry_base_delay": self.retry_base_delay,
            }
        return LLMClient.from_profile(
            profile_name,
            config_file=self._config_file,
            env_file=self._env_file,
            log_file=self._fallback_log_file(),
            enable_tracking=self.enable_tracking,
            backend=self.backend,
            **retry_options,
        )

    def _record_fallback_event(
        self,
        call_record: Dict[str, Any],
        classification: LLMErrorClassification,
        fallback_profile: str,
        retries: int,
        start_time: float,
    ) -> None:
        """记录原供应商失败及 fallback 决策，避免 fallback 变成不可见的旁路。"""
        duration_ms = int((asyncio.get_event_loop().time() - start_time) * 1000)
        call_record.update({
            "timestamp_end": self._get_current_timestamp(),
            "duration_ms": duration_ms,
            "status": "fallback",
            "response": None,
            "response_length": 0,
            "usage": None,
            "cost": None,
            "error": f"{classification.kind}: {classification.message}",
            "error_classification": classification.to_dict(),
            "retry_count": retries,
            "fallback_used": True,
            "fallback_to": fallback_profile,
            "fallback_reason": classification.kind,
        })
        if self.tracker:
            self.tracker.log_call_record(call_record)

    async def _run_completion_fallback(
        self,
        classification: LLMErrorClassification,
        fallback_profile: str,
        *,
        prompt: str,
        model: Optional[str],
        temperature: Optional[float],
        stage: Optional[str],
        metadata: Optional[Dict[str, Any]],
        max_tokens: Optional[int],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        print(
            f"[{self.api_name}] 检测到 {classification.kind}，"
            f"切换 fallback profile: {fallback_profile}"
        )
        try:
            fallback_client = self._build_fallback_client(fallback_profile)
            response = await fallback_client.get_completion(
                prompt=prompt,
                model=model,
                temperature=temperature,
                stage=stage,
                metadata=metadata,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
            )
        except Exception as fallback_error:
            fallback_classification = classify_llm_error(fallback_error)
            return LLMResponse(
                success=False,
                content="",
                error=(
                    f"原供应商 {classification.kind}，fallback {fallback_profile} 初始化/调用失败: "
                    f"{fallback_classification.kind}: {fallback_classification.message}"
                ),
                error_classification=classification.to_dict(),
                fallback_used=True,
                fallback_from=self.api_name,
                fallback_reason=classification.kind,
            )

        response.fallback_used = True
        response.fallback_from = self.api_name
        response.fallback_reason = classification.kind
        response.error_classification = classification.to_dict()
        return response

    async def _run_vision_fallback(
        self,
        classification: LLMErrorClassification,
        *,
        prompt: Optional[str],
        image_base64: Optional[Union[str, list]],
        model: Optional[str],
        temperature: Optional[float],
        stage: Optional[str],
        metadata: Optional[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        content_parts: Optional[list] = None,
    ) -> Optional[LLMResponse]:
        fallback_profile = self._fallback_profile_for_error(classification)
        if not fallback_profile:
            return None
        print(
            f"[{self.api_name}] 检测到 {classification.kind}，"
            f"切换 fallback profile: {fallback_profile}"
        )
        try:
            fallback_client = self._build_fallback_client(fallback_profile)
            response = await fallback_client.get_vision_completion(
                prompt=prompt,
                image_base64=image_base64,
                model=model,
                temperature=temperature,
                stage=stage,
                metadata=metadata,
                system_prompt=system_prompt,
                content_parts=content_parts,
            )
        except Exception as fallback_error:
            fallback_classification = classify_llm_error(fallback_error)
            return LLMResponse(
                success=False,
                content="",
                error=(
                    f"原供应商 {classification.kind}，fallback {fallback_profile} 初始化/调用失败: "
                    f"{fallback_classification.kind}: {fallback_classification.message}"
                ),
                error_classification=classification.to_dict(),
                fallback_used=True,
                fallback_from=self.api_name,
                fallback_reason=classification.kind,
            )
        response.fallback_used = True
        response.fallback_from = self.api_name
        response.fallback_reason = classification.kind
        response.error_classification = classification.to_dict()
        return response

    def _annotate_stream_fallback_record(
        self,
        call_record: Dict[str, Any],
        classification: LLMErrorClassification,
        fallback_profile: str,
        start_time: float,
        *,
        usage: Optional[TokenUsage] = None,
    ) -> None:
        if usage is not None and self.tracker:
            # Audit only: settlement sums top-level usage and cost irrespective of status.
            call_record["provider_attempt"] = {
                "usage": usage.__dict__,
                "cost": self.tracker.pricing_config.calculate_cost(
                    usage=usage,
                    model_name=call_record["model"],
                    provider=call_record["provider"],
                ),
            }
        self._record_fallback_event(
            call_record,
            classification,
            fallback_profile,
            retries=0,
            start_time=start_time,
        )
    
    async def get_vision_completion(
        self,
        prompt: Optional[str] = None,
        image_base64: Optional[Union[str, list]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        content_parts: Optional[list] = None,
    ) -> LLMResponse:
        """
        获取包含图片的LLM完成结果（vision API）

        Args:
            prompt: 提示词（与 image_base64 搭配的传统单文本块形态）
            image_base64: Base64编码的图片数据，单张（str）或多张（list[str]）
            model: 模型名称，如果为None则使用默认模型
            temperature: 温度参数，如果为None则使用默认温度
            stage: 阶段名称，用于路由覆盖（可选）
            metadata: 额外的元数据，会被记录到日志中（可选）
            system_prompt: 系统提示词（可选）
            content_parts: 完整的多模态 user 消息体（可选，OpenAI content
                parts 格式）。给出时忽略 prompt/image_base64，用于文本与
                多图交错排布（如"文件名+图片"配对清单）的场景

        Returns:
            LLMResponse对象，包含成功状态、内容、用量、成本等信息
        """
        if getattr(self, "backend", "native") == "ppai":
            from . import ppai_backend
            return await ppai_backend.get_vision_completion(
                self,
                prompt=prompt,
                image_base64=image_base64,
                model=model,
                temperature=temperature,
                stage=stage,
                metadata=metadata,
                system_prompt=system_prompt,
                content_parts=content_parts,
            )
        # 生成调用ID和开始时间
        call_id = self._generate_call_id()
        timestamp_start = self._get_current_timestamp()
        start_time = asyncio.get_event_loop().time()

        # 确定最终使用的参数
        model_name = self._resolve_model_name(model)
        temperature_effective = (
            temperature
            if temperature is not None
            else self.default_temperature
        )

        # 构建vision消息
        if content_parts is not None:
            user_content = content_parts
            image_count = sum(
                1 for p in content_parts
                if isinstance(p, dict) and p.get("type") == "image_url"
            )
        else:
            images = (
                [image_base64] if isinstance(image_base64, str)
                else list(image_base64 or [])
            )
            user_content = [{"type": "text", "text": prompt or ""}]
            for b64 in images:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                })
            image_count = len(images)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})

        # 构建初始元数据记录
        call_record = {
            "call_id": call_id,
            "timestamp_start": timestamp_start,
            "api_name": self.api_name,
            "provider": self.provider,
            "model": model_name,
            "temperature": temperature_effective,
            "prompt": prompt if content_parts is None else "(multimodal content_parts)",
            "prompt_length": len(prompt) if prompt else 0,
            "has_image": image_count > 0,
            "image_count": image_count,
            "stage": stage,
        }
        
        # 添加用户提供的额外元数据
        if metadata:
            call_record["metadata"] = metadata
        
        # 执行调用（带重试机制）
        retries = 0
        last_error = None
        last_classification: Optional[LLMErrorClassification] = None
        
        while retries <= self.max_retries:
            try:
                print(f"[{call_id}] 调用Vision API: {self.api_name}, 模型: {model_name}, 重试: {retries}/{self.max_retries}")
                
                response = await self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature_effective,
                )
                
                # 提取响应内容
                if hasattr(response, 'choices') and response.choices:
                    content = response.choices[0].message.content or ""
                else:
                    raise ValueError("API返回了意外的响应格式")
                
                # 检测空响应
                if not content.strip():
                    raise ValueError("Empty response from LLM")
                
                # 提取Token使用量
                usage = (
                    TokenUsageTracker.extract_usage_from_response(response)
                    if hasattr(response, "usage") and response.usage
                    else None
                )
                
                # 计算成本
                cost = None
                if usage and self.tracker:
                    cost = self.tracker.pricing_config.calculate_cost(
                        usage=usage,
                        model_name=model_name,
                        provider=self.provider
                    )
                
                # 计算耗时
                end_time = asyncio.get_event_loop().time()
                duration_ms = int((end_time - start_time) * 1000)
                timestamp_end = self._get_current_timestamp()
                
                # 补完调用记录
                call_record.update({
                    "timestamp_end": timestamp_end,
                    "duration_ms": duration_ms,
                    "status": "success",
                    "response": content,
                    "response_length": len(content),
                    "usage": usage.__dict__ if usage else None,
                    "cost": cost,
                    "error": None,
                    "retry_count": retries
                })
                
                # 记录到追踪器
                if self.tracker:
                    self.tracker.log_call_record(call_record)
                
                print(f"[{call_id}] ✅ Vision调用成功 ({duration_ms}ms)")
                if usage:
                    cache_info = ""
                    if usage.prompt_cache_hit_tokens > 0:
                        cache_info = f" (cache_hit={usage.prompt_cache_hit_tokens}, miss={usage.prompt_cache_miss_tokens})"
                    print(f"[{call_id}] Token: {usage.prompt_tokens}+{usage.completion_tokens}={usage.total_tokens}{cache_info}")
                if cost:
                    currency = cost.get('currency', 'USD')
                    symbol = '¥' if currency == 'CNY' else '$'
                    print(f"[{call_id}] Cost: {symbol}{cost.get('primary_cost', 0):.6f} {currency}")
                
                # 返回成功响应
                return LLMResponse(
                    success=True,
                    content=content,
                    usage=usage,
                    cost=cost,
                    error=None,
                    call_id=call_id,
                    duration_ms=duration_ms
                )
                
            except ValueError as e:
                # 空响应或格式错误（供应商异常输出）
                is_empty = "Empty response from LLM" in str(e)
                if is_empty:
                    last_error = f"空响应: {str(e)}"
                    print(f"[{call_id}] ⚠️ 收到空响应，重试中...")
                else:
                    last_error = f"值错误: {str(e)}"
                    print(f"[{call_id}] ❌ 值错误: {e}")

                classification = self._classify_value_error(e, retries)
                if classification is not None:
                    last_classification = classification
                    fallback_profile = self._fallback_profile_for_error(classification)
                    if fallback_profile:
                        fallback_response = await self._run_vision_fallback(
                            classification,
                            prompt=prompt,
                            image_base64=image_base64,
                            model=model,
                            temperature=temperature,
                            stage=stage,
                            metadata=metadata,
                            system_prompt=system_prompt,
                            content_parts=content_parts,
                        )
                        self._record_fallback_event(
                            call_record, classification, fallback_profile, retries, start_time
                        )
                        return fallback_response
                if not is_empty:
                    break  # 格式错误不重试（无 fallback 可用时）

            except Exception as e:
                classification = classify_llm_error(e)
                last_classification = classification
                last_error = f"{classification.kind}: {classification.message}"

                fallback_profile = self._fallback_profile_for_error(classification)
                if fallback_profile:
                    fallback_response = await self._run_vision_fallback(
                        classification,
                        prompt=prompt,
                        image_base64=image_base64,
                        model=model,
                        temperature=temperature,
                        stage=stage,
                        metadata=metadata,
                        system_prompt=system_prompt,
                        content_parts=content_parts,
                    )
                    self._record_fallback_event(
                        call_record, classification, fallback_profile, retries, start_time
                    )
                    return fallback_response

                level = "⚠️" if classification.retryable else "❌"
                print(f"[{call_id}] {level} {last_error}")
                if not classification.retryable:
                    break
            
            # 重试逻辑
            retries += 1
            if retries <= self.max_retries:
                delay = self.retry_base_delay * (2 ** (retries - 1))
                print(f"[{call_id}] 等待 {delay} 秒后重试...")
                await asyncio.sleep(delay)
        
        # 所有重试都失败，记录失败
        end_time = asyncio.get_event_loop().time()
        duration_ms = int((end_time - start_time) * 1000)
        timestamp_end = self._get_current_timestamp()
        
        call_record.update({
            "timestamp_end": timestamp_end,
            "duration_ms": duration_ms,
            "status": "failure",
            "response": None,
            "response_length": 0,
            "usage": None,
            "cost": None,
            "error": last_error,
            "error_classification": last_classification.to_dict() if last_classification else None,
            "retry_count": retries
        })
        
        if self.tracker:
            self.tracker.log_call_record(call_record)
        
        print(f"[{call_id}] ❌ Vision调用失败: {last_error}")
        
        return LLMResponse(
            success=False,
            content="",
            usage=None,
            cost=None,
            error=last_error,
            call_id=call_id,
            duration_ms=duration_ms,
            error_classification=last_classification.to_dict() if last_classification else None,
        )
    
    async def _get_completion_via_stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """force_stream profile 的非流式接口实现：内部走流式并聚合 content。

        用于非流式聚合有缺陷的网关（如 magua 的 deepseek-v4.1-flash，非流式
        固定 500 "empty response content"）。usage/cost/调用记录由
        _stream_events 落盘，这里只组装 LLMResponse，不重复记录。
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        sink: Dict[str, Any] = {}
        parts: list = []
        async for kind, text in self._stream_events(
            model=model,
            temperature=temperature,
            stage=stage,
            metadata=metadata,
            max_tokens=max_tokens,
            messages=messages,
            record_sink=sink,
        ):
            if kind == "content":
                parts.append(text)

        content = "".join(parts)
        error_msg = sink.get("error")
        if not error_msg and not content.strip():
            error_msg = "空响应: Empty response from LLM"
        return LLMResponse(
            success=error_msg is None,
            content=content,
            usage=None,
            cost=sink.get("cost"),
            error=error_msg,
            call_id=sink.get("call_id"),
            duration_ms=sink.get("duration_ms"),
            error_classification=sink.get("error_classification"),
        )

    def _classify_value_error(self, error: ValueError, retries: int) -> Optional[LLMErrorClassification]:
        """空响应/异常响应格式归为供应商异常输出，决定是否允许 fallback。

        空响应先按既有行为重试原供应商，最后一次重试仍为空才允许 fallback；
        响应格式异常（如 200 但无 choices——DeepSeek 排队 900 秒后的典型
        表现）直接允许 fallback。
        """
        text = str(error)
        if "Empty response from LLM" in text:
            if retries < self.max_retries:
                return None
            return LLMErrorClassification(
                kind="empty_response",
                message=text,
                retryable=False,
                fallback_eligible=True,
            )
        return LLMErrorClassification(
            kind="unexpected_response",
            message=text,
            retryable=False,
            fallback_eligible=True,
        )

    async def get_completion(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> LLMResponse:
        """
        获取LLM完成结果（核心方法）
        
        Args:
            prompt: 提示词
            model: 模型名称，如果为None则使用默认模型
            temperature: 温度参数，如果为None则使用默认温度
            stage: 阶段名称，用于路由覆盖（可选）
            metadata: 额外的元数据，会被记录到日志中（可选）
            
        Returns:
            LLMResponse对象，包含成功状态、内容、用量、成本等信息
        """
        if getattr(self, "backend", "native") == "ppai":
            from . import ppai_backend
            return await ppai_backend.get_completion(
                self,
                prompt=prompt,
                model=model,
                temperature=temperature,
                stage=stage,
                metadata=metadata,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                extra_body=extra_body,
                reasoning_effort=reasoning_effort,
            )
        if getattr(self, "force_stream", False) and self.protocol == "openai_chat":
            return await self._get_completion_via_stream(
                prompt=prompt,
                model=model,
                temperature=temperature,
                stage=stage,
                metadata=metadata,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
            )
        # 生成调用ID和开始时间
        call_id = self._generate_call_id()
        timestamp_start = self._get_current_timestamp()
        start_time = asyncio.get_event_loop().time()
        
        # 确定最终使用的参数
        model_name = self._resolve_model_name(model)
        temperature_effective = (
            temperature
            if temperature is not None
            else self.default_temperature
        )
        
        # 构建初始元数据记录
        call_record = {
            "call_id": call_id,
            "timestamp_start": timestamp_start,
            "api_name": self.api_name,
            "provider": self.provider,
            "family": self.family,
            "protocol": self.protocol,
            "model": model_name,
            "temperature": temperature_effective,
            "prompt": prompt,
            "prompt_length": len(prompt),
            "stage": stage,
        }
        
        # 添加用户提供的额外元数据
        if metadata:
            call_record["metadata"] = metadata
        
        # 执行调用（带重试机制）
        retries = 0
        last_error = None
        last_classification: Optional[LLMErrorClassification] = None
        
        while retries <= self.max_retries:
            try:
                print(f"[{call_id}] 调用API: {self.api_name}, 模型: {model_name}, 重试: {retries}/{self.max_retries}")

                if self.protocol == "openai_responses":
                    create_kwargs: Dict[str, Any] = {
                        "model": model_name,
                        "input": prompt,
                        "temperature": temperature_effective,
                    }
                    if max_tokens is not None:
                        create_kwargs["max_output_tokens"] = max_tokens
                    response = await self.client.responses.create(**create_kwargs)
                    content = getattr(response, "output_text", "") or ""
                else:
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt})
                    create_kwargs = {
                        "model": model_name,
                        "messages": messages,
                        "temperature": temperature_effective,
                    }
                    if max_tokens is not None:
                        create_kwargs["max_tokens"] = max_tokens
                    self._apply_thinking_kwargs(
                        create_kwargs, extra_body=extra_body, reasoning_effort=reasoning_effort
                    )
                    response = await self.client.chat.completions.create(**create_kwargs)

                    # 兼容网关可能返回 HTTP 200 但缺少 message，按异常响应切换供应商。
                    choices = getattr(response, "choices", None)
                    if not isinstance(choices, (list, tuple)) or not choices:
                        raise ValueError("API返回了意外的响应格式")
                    message = getattr(choices[0], "message", None)
                    content = getattr(message, "content", None)
                    if message is None or (content is not None and not isinstance(content, str)):
                        raise ValueError("API返回了意外的响应格式")
                    content = content or ""
                
                # 检测空响应
                if not content.strip():
                    raise ValueError("Empty response from LLM")
                
                # 提取Token使用量
                usage = (
                    TokenUsageTracker.extract_usage_from_response(response)
                    if hasattr(response, "usage") and response.usage
                    else None
                )
                
                # 计算成本
                cost = None
                if usage and self.tracker:
                    cost = self.tracker.pricing_config.calculate_cost(
                        usage=usage,
                        model_name=model_name,
                        provider=self.provider
                    )
                
                # 计算耗时
                end_time = asyncio.get_event_loop().time()
                duration_ms = int((end_time - start_time) * 1000)
                timestamp_end = self._get_current_timestamp()
                
                # 补完调用记录
                call_record.update({
                    "timestamp_end": timestamp_end,
                    "duration_ms": duration_ms,
                    "status": "success",
                    "response": content,
                    "response_length": len(content),
                    "usage": usage.__dict__ if usage else None,
                    "cost": cost,
                    "error": None,
                    "retry_count": retries
                })
                
                # 记录到追踪器
                if self.tracker:
                    self.tracker.log_call_record(call_record)
                
                print(f"[{call_id}] ✅ 调用成功 ({duration_ms}ms)")
                if usage:
                    cache_info = ""
                    if usage.prompt_cache_hit_tokens > 0:
                        cache_info = f" (cache_hit={usage.prompt_cache_hit_tokens}, miss={usage.prompt_cache_miss_tokens})"
                    print(f"[{call_id}] Token: {usage.prompt_tokens}+{usage.completion_tokens}={usage.total_tokens}{cache_info}")
                if cost:
                    currency = cost.get('currency', 'USD')
                    symbol = '¥' if currency == 'CNY' else '$'
                    print(f"[{call_id}] Cost: {symbol}{cost.get('primary_cost', 0):.6f} {currency}")
                
                # 返回成功响应
                return LLMResponse(
                    success=True,
                    content=content,
                    usage=usage,
                    cost=cost,
                    error=None,
                    call_id=call_id,
                    duration_ms=duration_ms
                )
                
            except ValueError as e:
                # 空响应或格式错误（供应商异常输出）
                is_empty = "Empty response from LLM" in str(e)
                if is_empty:
                    last_error = f"空响应: {str(e)}"
                    print(f"[{call_id}] ⚠️ 收到空响应，重试中...")
                else:
                    last_error = f"值错误: {str(e)}"
                    print(f"[{call_id}] ❌ 值错误: {e}")

                classification = self._classify_value_error(e, retries)
                if classification is not None:
                    last_classification = classification
                    fallback_profile = self._fallback_profile_for_error(classification)
                    if fallback_profile:
                        fallback_response = await self._run_completion_fallback(
                            classification,
                            fallback_profile,
                            prompt=prompt,
                            model=model,
                            temperature=temperature,
                            stage=stage,
                            metadata=metadata,
                            max_tokens=max_tokens,
                            system_prompt=system_prompt,
                        )
                        self._record_fallback_event(
                            call_record, classification, fallback_profile, retries, start_time
                        )
                        return fallback_response
                if not is_empty:
                    break  # 格式错误不重试（无 fallback 可用时）

            except Exception as e:
                classification = classify_llm_error(e)
                last_classification = classification
                last_error = f"{classification.kind}: {classification.message}"

                fallback_profile = self._fallback_profile_for_error(classification, retries=retries)
                if fallback_profile:
                    fallback_response = await self._run_completion_fallback(
                        classification,
                        fallback_profile,
                        prompt=prompt,
                        model=model,
                        temperature=temperature,
                        stage=stage,
                        metadata=metadata,
                        max_tokens=max_tokens,
                        system_prompt=system_prompt,
                    )
                    self._record_fallback_event(
                        call_record, classification, fallback_profile, retries, start_time
                    )
                    return fallback_response

                level = "⚠️" if classification.retryable else "❌"
                print(f"[{call_id}] {level} {last_error}")
                if not classification.retryable:
                    break
            
            # 重试逻辑
            retries += 1
            if retries <= self.max_retries:
                delay = self.retry_base_delay * (2 ** (retries - 1))
                print(f"[{call_id}] 等待 {delay} 秒后重试...")
                await asyncio.sleep(delay)
        
        # 所有重试都失败，记录失败
        end_time = asyncio.get_event_loop().time()
        duration_ms = int((end_time - start_time) * 1000)
        timestamp_end = self._get_current_timestamp()
        
        call_record.update({
            "timestamp_end": timestamp_end,
            "duration_ms": duration_ms,
            "status": "failure",
            "response": None,
            "response_length": 0,
            "usage": None,
            "cost": None,
            "error": last_error,
            "error_classification": last_classification.to_dict() if last_classification else None,
            "retry_count": retries
        })
        
        if self.tracker:
            self.tracker.log_call_record(call_record)
        
        print(f"[{call_id}] ❌ 调用失败: {last_error}")
        
        return LLMResponse(
            success=False,
            content="",
            usage=None,
            cost=None,
            error=last_error,
            call_id=call_id,
            duration_ms=duration_ms,
            error_classification=last_classification.to_dict() if last_classification else None,
        )
    
    async def get_json_completion(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[Union[Dict[str, Any], List[Any]]]:
        """
        获取JSON格式的LLM完成结果

        内部调用 get_completion()，然后使用 extract_and_repair_json() 解析响应。
        三级解析策略：直接解析 → json5宽容解析 → json_repair修复。

        Args:
            prompt: 提示词
            model: 模型名称
            temperature: 温度参数
            stage: 阶段名称（用于元数据标注）
            metadata: 额外元数据
            max_tokens: 最大输出 token 数

        Returns:
            解析后的JSON对象（Dict或List），解析失败返回None
        """
        from .prompt_utils import extract_and_repair_json

        response = await self.get_completion(
            prompt=prompt,
            model=model,
            temperature=temperature,
            stage=stage,
            metadata=metadata,
            max_tokens=max_tokens,
        )

        if not response.success:
            print(f"[{response.call_id}] get_json_completion: LLM调用失败 - {response.error}")
            return None

        try:
            return extract_and_repair_json(response.content)
        except (ValueError, json.JSONDecodeError) as e:
            print(f"[{response.call_id}] get_json_completion: JSON解析失败 - {e}")
            return None

    async def _stream_events(
        self,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        record_sink: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[Tuple[str, str], None]:
        """
        流式调用的内部实现，逐 chunk yield (kind, text) 事件。

        kind 取值：
        - "reasoning": 思考过程片段（delta.reasoning_content，仅思考模式下有）
        - "content":   正式回答片段（delta.content）

        流结束后自动记录 token usage 和成本（response 只含 content，不含 reasoning）。

        Args:
            prompt: 提示词（与 messages 二选一）
            model: 模型名称
            temperature: 温度参数
            stage: 阶段名称
            metadata: 额外元数据
            max_tokens: 最大输出 token 数
            messages: OpenAI messages 数组（优先于 prompt）
            record_sink: 可选的可变 dict，流结束时被 update 为本次调用的完整
                call_record（含 call_id/usage/cost）。并发调用方应各传各的
                dict，避免共享 client 实例时互相覆盖。fallback 路径会透传，
                最终落入的是真正产生 usage 的那次调用记录。

        Yields:
            (kind, text) 二元组
        """
        if getattr(self, "backend", "native") == "ppai":
            from . import ppai_backend
            async for event in ppai_backend.stream_events(
                self,
                prompt=prompt,
                model=model,
                temperature=temperature,
                stage=stage,
                metadata=metadata,
                max_tokens=max_tokens,
                messages=messages,
                record_sink=record_sink,
            ):
                yield event
            return
        if self.protocol != "openai_chat":
            raise ValueError(f"Streaming 仅支持 openai_chat 协议，当前: {self.protocol}")

        if messages is None and prompt is None:
            raise ValueError("prompt 和 messages 至少提供一个")

        call_id = self._generate_call_id()
        timestamp_start = self._get_current_timestamp()
        start_time = asyncio.get_event_loop().time()

        model_name = self._resolve_model_name(model)
        temperature_effective = (
            temperature if temperature is not None else self.default_temperature
        )

        call_record: Dict[str, Any] = {
            "call_id": call_id,
            "timestamp_start": timestamp_start,
            "api_name": self.api_name,
            "provider": self.provider,
            "family": self.family,
            "protocol": self.protocol,
            "model": model_name,
            "temperature": temperature_effective,
            **_stream_prompt_fields(prompt, messages),
            "stage": stage,
            "streaming": True,
        }
        if metadata:
            call_record["metadata"] = metadata

        final_messages = messages if messages else [{"role": "user", "content": prompt}]

        create_kwargs: Dict[str, Any] = {
            "model": model_name,
            "messages": final_messages,
            "temperature": temperature_effective,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            create_kwargs["max_tokens"] = max_tokens

        self._apply_thinking_kwargs(create_kwargs)

        full_content = []
        usage = None
        finish_reason = None
        error_msg = None
        error_classification: Optional[LLMErrorClassification] = None

        try:
            stream = await self.client.chat.completions.create(**create_kwargs)

            async for chunk in stream:
                if chunk.choices:
                    choice = chunk.choices[0]
                    reason = _normalize_stream_finish_reason(getattr(choice, "finish_reason", None))
                    if reason is not None and (
                        finish_reason is None or reason in {"length", _INVALID_STREAM_FINISH_REASON}
                    ):
                        finish_reason = reason
                    delta = choice.delta
                    if delta:
                        reasoning = getattr(delta, "reasoning_content", None)
                        if reasoning:
                            yield ("reasoning", reasoning)
                        if delta.content:
                            full_content.append(delta.content)
                            yield ("content", delta.content)

                if hasattr(chunk, 'usage') and chunk.usage:
                    usage = TokenUsageTracker.extract_usage_from_response(chunk)

        except Exception as e:
            if finish_reason != _INVALID_STREAM_FINISH_REASON:
                error_classification = _classify_stream_error(e, call_record)
            fallback_profile = (
                self._fallback_profile_for_error(error_classification)
                if not full_content and finish_reason is None else None
            )
            if fallback_profile:
                try:
                    fallback_client = self._build_fallback_client(fallback_profile)
                except Exception as fallback_error:
                    error_classification = _classify_stream_error(fallback_error, call_record)
                else:
                    self._annotate_stream_fallback_record(
                        call_record, error_classification, fallback_profile, start_time, usage=usage,
                    )
                    print(f"[{call_id}] {error_classification.kind}，切换 fallback profile: {fallback_profile}")
                    async for event in fallback_client._stream_events(
                        prompt=prompt,
                        model=model,
                        temperature=temperature,
                        stage=stage,
                        metadata=metadata,
                        max_tokens=max_tokens,
                        messages=messages,
                        record_sink=record_sink,
                    ):
                        yield event
                    return

            if error_classification is not None:
                error_msg = f"{error_classification.kind}: {error_classification.message}"

        if finish_reason == "length":
            error_msg = "output_truncated: finish_reason=length"
        elif finish_reason == _INVALID_STREAM_FINISH_REASON:
            error_msg = _INVALID_STREAM_FINISH_ERROR
        elif error_msg is None and finish_reason is None:
            error_msg = "incomplete_stream: missing finish_reason"

        end_time = asyncio.get_event_loop().time()
        duration_ms = int((end_time - start_time) * 1000)
        content_str = "".join(full_content)

        cost = None
        if usage and self.tracker:
            cost = self.tracker.pricing_config.calculate_cost(
                usage=usage, model_name=model_name, provider=self.provider
            )

        call_record.update({
            "timestamp_end": self._get_current_timestamp(),
            "duration_ms": duration_ms,
            "status": "success" if not error_msg else "failure",
            "response": content_str,
            "response_length": len(content_str),
            "usage": usage.__dict__ if usage else None,
            "cost": cost,
            "finish_reason": finish_reason,
            "error": error_msg,
            "error_classification": error_classification.to_dict() if error_classification else None,
            "retry_count": 0,
        })

        if self.tracker:
            self.tracker.log_call_record(call_record)

        if record_sink is not None:
            record_sink.clear()
            record_sink.update(call_record)

        if error_msg:
            print(f"[{call_id}] {error_msg}")
        else:
            print(f"[{call_id}] Streaming完成 ({duration_ms}ms, {len(content_str)} chars)")

    async def get_streaming_completion(
        self,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        流式获取LLM完成结果

        逐 chunk yield delta content（思考过程被丢弃）。流结束后自动记录
        token usage 和成本。需要思考过程时改用 stream_with_reasoning。

        Yields:
            每个 chunk 的文本片段
        """
        async for kind, text in self._stream_events(
            prompt=prompt,
            model=model,
            temperature=temperature,
            stage=stage,
            metadata=metadata,
            max_tokens=max_tokens,
            messages=messages,
        ):
            if kind == "content":
                yield text

    async def stream_with_reasoning(
        self,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stage: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        record_sink: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[Tuple[str, str], None]:
        """
        流式获取LLM完成结果，包含思考过程。

        逐 chunk yield (kind, text)：kind 为 "reasoning"（思考片段，
        仅思考模式下有）或 "content"（正式回答片段）。

        record_sink：可选可变 dict，流结束时回填本次调用的 call_record
        （含 usage/cost），供计费落库使用；fallback 时落入实际生效调用的记录。
        messages 支持 OpenAI 多模态 content parts。消费方应排空流并检查
        status；收到正文片段不代表调用成功。

        Yields:
            (kind, text) 二元组
        """
        async for event in self._stream_events(
            prompt=prompt,
            model=model,
            temperature=temperature,
            stage=stage,
            metadata=metadata,
            max_tokens=max_tokens,
            messages=messages,
            record_sink=record_sink,
        ):
            yield event

    def get_session_summary(self) -> Dict[str, Any]:
        """
        获取当前会话的统计摘要
        
        Returns:
            包含调用次数、成功率、总成本等信息的字典
        """
        if not self.tracker:
            return {"error": "Tracking is disabled"}
        return self.tracker.get_session_summary()
    
    def reset_session(self):
        """重置会话统计"""
        if self.tracker:
            self.tracker.reset_session()
            print("✅ 会话统计已重置")
    
    def export_session(self, output_file: str):
        """
        导出会话记录到JSON文件
        
        Args:
            output_file: 输出文件路径
        """
        if self.tracker:
            self.tracker.export_session_to_json(output_file)
    
    async def process_batch_with_manager(
        self,
        task_manager: 'TaskManager',
        input_data: Dict[str, str],
        prompt_template: Optional[str] = None,
        max_concurrent: int = 5,
        **llm_kwargs
    ) -> Dict[str, Any]:
        """
        使用 TaskManager 批量处理任务
        
        Args:
            task_manager: TaskManager 实例
            input_data: {unique_id: text} 的映射字典
            prompt_template: Prompt 模板（可选，用 {text} 占位符），如果为None则直接使用text
            max_concurrent: 最大并发数
            **llm_kwargs: 传递给 get_completion 的其他参数（如 temperature, model 等）
            
        Returns:
            处理摘要统计字典
            
        Example:
            task_mgr = TaskManager("tasks/batch.jsonl")
            input_data = {"doc_001": "文本1", "doc_002": "文本2"}
            
            summary = await client.process_batch_with_manager(
                task_manager=task_mgr,
                input_data=input_data,
                prompt_template="请处理：{text}",
                max_concurrent=10,
                temperature=0.7
            )
        """
        # 获取待处理任务
        pending_ids = task_manager.get_pending_tasks()
        
        if not pending_ids:
            print("✅ 没有待处理的任务")
            return task_manager.get_statistics()
        
        print(f"📋 开始处理 {len(pending_ids)} 个待处理任务...")
        print(f"⚙️  并发数: {max_concurrent}")
        
        # 创建信号量控制并发
        semaphore = asyncio.Semaphore(max_concurrent)
        
        # 处理单个任务的函数
        async def process_one(unique_id: str, index: int):
            async with semaphore:
                # 获取文本
                text = input_data.get(unique_id)
                if text is None:
                    error_msg = f"在 input_data 中找不到 unique_id: {unique_id}"
                    print(f"[{index}/{len(pending_ids)}] ❌ {unique_id}: {error_msg}")
                    task_manager.update_task_failure(unique_id, "N/A", error_msg)
                    return
                
                # 构建 prompt
                if prompt_template:
                    prompt = prompt_template.replace("{text}", text)
                else:
                    prompt = text
                
                # 调用 LLM
                print(f"[{index}/{len(pending_ids)}] 🔄 处理中: {unique_id}")
                
                response = await self.get_completion(
                    prompt=prompt,
                    metadata={"unique_id": unique_id},
                    **llm_kwargs
                )
                
                # 更新任务状态
                if response.success:
                    task_manager.update_task_success(unique_id, response.call_id)
                    print(f"[{index}/{len(pending_ids)}] ✅ 成功: {unique_id} (call_id: {response.call_id})")
                else:
                    task_manager.update_task_failure(unique_id, response.call_id or "N/A", response.error or "Unknown error")
                    print(f"[{index}/{len(pending_ids)}] ❌ 失败: {unique_id} - {response.error}")
        
        # 并发处理所有任务
        tasks = [
            process_one(uid, i+1) 
            for i, uid in enumerate(pending_ids)
        ]
        
        await asyncio.gather(*tasks)
        
        # 返回统计信息
        stats = task_manager.get_statistics()
        
        print("\n" + "="*60)
        print("批量处理完成")
        print("="*60)
        print(f"总任务数:   {stats['total']}")
        print(f"成功:       {stats['success']}")
        print(f"失败:       {stats['failed']}")
        print(f"待处理:     {stats['pending']}")
        print(f"成功率:     {stats['success_rate']*100:.1f}%")
        print("="*60 + "\n")
        
        return stats


# 测试代码
if __name__ == "__main__":
    import asyncio
    
    async def test_client():
        print("=== LLMClient 测试 ===\n")
        
        # 创建客户端
        client = LLMClient(
            api_name="yunwu_gemini",
            log_file="test_logs/test_llm_activity.jsonl"
        )
        
        # 测试调用
        response = await client.get_completion(
            prompt="你好，请用一句话介绍自己。",
            temperature=0.7,
            metadata={"test": True, "purpose": "greeting"}
        )
        
        print(f"\n响应:")
        print(f"- 成功: {response.success}")
        print(f"- 内容: {response.content[:100]}...")
        print(f"- Call ID: {response.call_id}")
        
        if response.usage:
            print(f"- Token使用: {response.usage.total_tokens}")
        
        if response.cost:
            print(f"- 成本: ${response.cost.get('primary_cost', 0):.6f}")
        
        # 打印会话摘要
        print("\n会话摘要:")
        import json
        print(json.dumps(client.get_session_summary(), ensure_ascii=False, indent=2))
    
    # 运行测试
    asyncio.run(test_client())
