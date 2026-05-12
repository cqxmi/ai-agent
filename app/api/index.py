from fastapi import Request, Response
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

# ======================
# 全局响应包装中间件
# ======================
async def global_response_wrapper(request: Request, call_next):
    try:
        response: Response = await call_next(request)

        # 正常 0 响应 → 包装成统一格式
        if response.status_code == 200:
            body = b""
            async for chunk in response.body_iterator:
                body += chunk

            import json
            data = json.loads(body)
            return JSONResponse({
                "code": 0,
                "data": data,
                "success": True
            })

        # 其他状态码
        return JSONResponse({
            "code": response.status_code,
            "data": None,
            "success": False,
            "message": "AI调用失败"
        }, status_code=response.status_code)

    # 4. 参数验证错误（422）
    except RequestValidationError as exc:
        return JSONResponse({
            "code": 422,
            "data": None,
            "success": False,
            "message": f"AI调用失败：参数错误，{exc.errors()}"
        })

    except Exception as e:
        return JSONResponse({
            "code": 500,
            "data": None,
            "success": False,
            "message": f"AI调用失败：{str(e)}"
        }, status_code=500)
