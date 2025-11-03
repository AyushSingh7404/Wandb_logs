"""
FastAPI endpoint to fetch W&B metric, system, and charts data for plotting.

Updated: Uses external encryption/decryption APIs for secure data transfer.
         All time-series data uses [[x, y], ...] format.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import wandb
from wandb.apis.public import Api
import os
from datetime import datetime
import requests
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="W&B Metric and System API",
    description="Fetch Weights & Biases data in structured format with time-series alignment",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== External API Configuration =====
ENCRYPTION_API_URL = os.getenv("ENCRYPTION_API_URL") or os.environ.get("ENCRYPTION_API_URL")
DECRYPTION_API_URL = os.getenv("DECRYPTION_API_URL") or os.environ.get("DECRYPTION_API_URL")

if not ENCRYPTION_API_URL:
    raise RuntimeError("ENCRYPTION_API_URL not set. Please set it in .env file or environment variable.")
if not DECRYPTION_API_URL:
    raise RuntimeError("DECRYPTION_API_URL not set. Please set it in .env file or environment variable.")

# Disable SSL warnings (optional, for cleaner logs)
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def encrypt_data(data: dict) -> str:
    """
    Encrypt data using external encryption API.
    Returns the encrypted string from the 'details' field.
    """
    try:
        response = requests.post(
            ENCRYPTION_API_URL,
            json=data,
            headers={"Content-Type": "application/json"},
            timeout=30,
            verify=False  # Disable SSL verification
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get("status") != "10000":
            raise ValueError(f"Encryption failed: {result.get('msg', 'Unknown error')}")
        
        encrypted_value = result.get("details")
        if not encrypted_value:
            raise ValueError("No encrypted data returned from encryption API")
        
        return encrypted_value
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Encryption API request failed: {str(e)}")
    except Exception as e:
        raise ValueError(f"Encryption failed: {str(e)}")

def decrypt_data(encrypted_str: str) -> dict:
    """
    Decrypt data using external decryption API.
    Returns the decrypted dictionary from the 'details' field.
    """
    try:
        response = requests.post(
            DECRYPTION_API_URL,
            json={"details": encrypted_str},
            headers={"Content-Type": "application/json"},
            timeout=30,
            verify=False  # Disable SSL verification
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get("status") != "10000":
            raise ValueError(f"Decryption failed: {result.get('msg', 'Unknown error')}")
        
        decrypted_data = result.get("details")
        if not decrypted_data:
            raise ValueError("No decrypted data returned from decryption API")
        
        return decrypted_data
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Decryption API request failed: {str(e)}")
    except Exception as e:
        raise ValueError(f"Decryption failed: {str(e)}")

# ===== Models =====
class EncryptedRequest(BaseModel):
    data: str = Field(..., description="Encrypted data string")

    class Config:
        json_schema_extra = {
            "example": {
                "data": "U2FsdGVkX18ZWWatELUVy=="
            }
        }

class EncryptedResponse(BaseModel):
    data: str = Field(..., description="Encrypted response data")

class WandbLogsRequest(BaseModel):
    wandb_api_key: Optional[str] = Field(None, description="W&B API key (optional if WANDB_API_KEY env var set)")
    project_path: str = Field(..., description="Project path: entity/project")
    run_name: Optional[str] = Field(None, description="Filter by run name")
    run_id: Optional[str] = Field(None, description="Fetch specific run by ID")
    state_filter: Optional[str] = Field(None, description="Filter by state: finished, running, crashed, etc.")
    limit: Optional[int] = Field(None, description="Maximum number of runs to fetch")

class RunInfo(BaseModel):
    """Structured data for a single W&B run."""
    run_name: str
    run_id: str
    charts: List[Dict[str, Any]]
    coco: List[Dict[str, Any]]
    eval: List[Dict[str, Any]]
    train: List[Dict[str, Any]]
    system: List[Dict[str, Any]]

class WandbLogsResponse(BaseModel):
    success: bool
    project_path: str
    total_runs: int
    runs: List[RunInfo]
    message: Optional[str] = None

# ===== Helper Functions =====
def serialize_value(val):
    if isinstance(val, (str, int, float, bool, type(None))):
        return val
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, dict):
        return {k: serialize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [serialize_value(v) for v in val]
    return str(val)

def get_run_history(run, stream="default"):
    try:
        if stream == "events":
            hist = run.history(stream="events", pandas=False)
        else:
            hist = run.history(pandas=False)
        return [serialize_value(row) for row in hist] if hist else []
    except Exception:
        return []

def extract_global_steps(hist):
    step_to_row = {}
    for row in hist:
        step = row.get('step') or row.get('_step')
        if step is not None:
            step_to_row[step] = row
    return sorted(step_to_row.keys()), step_to_row

def categorize_metrics(hist, global_step, step_to_row):
    """
    Group metrics by category and return [[x, y], ...] pairs.
    Uses actual global_step metric values as x-axis when available.
    """
    special_keys = {'_step', '_runtime', '_timestamp'}
    all_keys = {
        key for row in hist 
        for key, value in row.items()
        if key not in special_keys and not isinstance(value, dict)
    }

    # Check if 'global_step' metric exists and extract its values
    steps_with_global_step = []
    global_step_values = {}
    
    for step in global_step:
        row = step_to_row.get(step, {})
        gs_value = row.get('global_step')
        if gs_value is not None:
            steps_with_global_step.append(step)
            global_step_values[step] = float(gs_value)

    # Decide which steps to use for x-axis
    if steps_with_global_step:
        x_axis_steps = steps_with_global_step
        use_global_step = True
    else:
        x_axis_steps = global_step
        use_global_step = False

    categories = {}

    for key in sorted(all_keys):
        if '/' in key:
            category, name = key.split('/', 1)
            display_name = key
        else:
            category, name = 'charts', key
            display_name = key

        if category not in categories:
            categories[category] = []

        paired_values = []
        for step in x_axis_steps:
            value = step_to_row.get(step, {}).get(key)
            if value is not None:
                x_value = global_step_values.get(step, float(step))
                paired_values.append([x_value, float(value)])

        if paired_values:
            categories[category].append({
                'name': display_name,
                'values': paired_values
            })

    return categories

def process_system_metrics(system_hist):
    """
    Process system metrics and align to time_seconds as [[t, value], ...]
    """
    if not system_hist:
        return [], []

    # Determine time axis
    if all('_runtime' in row for row in system_hist):
        time_to_row = {row['_runtime']: row for row in system_hist}
        time_seconds = sorted(time_to_row.keys())
        time_offset = 0
    else:
        timestamp_rows = [(row['_timestamp'], row) for row in system_hist if '_timestamp' in row]
        if not timestamp_rows:
            return [], []
        timestamps = [t for t, _ in timestamp_rows]
        time_offset = min(timestamps)
        time_seconds = [t - time_offset for t in sorted(timestamps)]
        time_to_row = {t + time_offset: row for t, row in timestamp_rows}

    system_keys = sorted({
        key for row in system_hist 
        for key in row 
        if key.startswith('system.') and not isinstance(row[key], dict)
    })

    system_metrics = []
    for key in system_keys:
        name = key
        values = []
        for t in time_seconds:
            original_t = t + time_offset
            row = time_to_row.get(original_t, {})
            value = row.get(key)
            if value is not None:
                values.append([float(t), float(value)])
        if values:
            system_metrics.append({'name': name, 'values': values})

    return time_seconds, system_metrics

def process_single_run(run):
    """
    Process a W&B run and extract all metrics in [[x,y], ...] format.
    """
    # Training metrics
    hist = get_run_history(run)
    global_step, step_to_row = extract_global_steps(hist)
    metric_categories = categorize_metrics(hist, global_step, step_to_row)

    # Get charts (which now includes global_step if it exists in the data)
    charts = metric_categories.get('charts', [])

    # System metrics
    system_hist = get_run_history(run, stream="events")
    time_seconds, system_metrics = process_system_metrics(system_hist)

    return RunInfo(
        run_name=run.name,
        run_id=run.id,
        charts=charts,
        coco=metric_categories.get('coco', []),
        eval=metric_categories.get('eval', []),
        train=metric_categories.get('train', []),
        system=system_metrics
    )

# ===== API Endpoints =====
@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "W&B Metric and System API",
        "version": "2.0.0",
        "endpoints": {
            "fetch_logs": "/wandb/logs (POST) - encrypted with external API",
            "health": "/health (GET)",
            "docs": "/docs"
        },
        "environment": {
            "wandb_api_key_set": bool(os.getenv("WANDB_API_KEY")),
            "encryption_api": ENCRYPTION_API_URL,
            "decryption_api": DECRYPTION_API_URL
        }
    }

@app.post("/wandb/logs", response_model=EncryptedResponse)
async def fetch_wandb_logs(encrypted_request: EncryptedRequest):
    try:
        # Decrypt request using external API
        try:
            decrypted_data = decrypt_data(encrypted_request.data)
            request = WandbLogsRequest(**decrypted_data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Failed to decrypt request: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid request format: {str(e)}")

        # API Key
        api_key = (
            request.wandb_api_key or 
            os.getenv("WANDB_API_KEY") or 
            os.environ.get("WANDB_API_KEY")
        )
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="W&B API key required. Provide 'wandb_api_key' in request or set WANDB_API_KEY in environment variable."
            )

        wandb.login(key=api_key)
        api = Api(api_key=api_key)

        # Single run by ID
        if request.run_id:
            try:
                run = api.run(f"{request.project_path}/{request.run_id}")
                run_info = process_single_run(run)
                response_data = WandbLogsResponse(
                    success=True,
                    project_path=request.project_path,
                    total_runs=1,
                    runs=[run_info],
                    message=f"Successfully fetched run: {request.run_id}"
                )
            except Exception as e:
                raise HTTPException(
                    status_code=404,
                    detail=f"Run '{request.run_id}' not found in '{request.project_path}': {str(e)}"
                )
        else:
            # Multiple runs
            filters = {"state": request.state_filter} if request.state_filter else {}
            runs = api.runs(request.project_path, filters=filters) if filters else api.runs(request.project_path)
            runs_data = []
            for run in runs:
                if request.run_name and run.name != request.run_name:
                    continue
                if request.limit and len(runs_data) >= request.limit:
                    break
                runs_data.append(process_single_run(run))

            if not runs_data and request.run_name:
                raise HTTPException(
                    status_code=404,
                    detail=f"No runs found with name '{request.run_name}' in '{request.project_path}'"
                )

            response_data = WandbLogsResponse(
                success=True,
                project_path=request.project_path,
                total_runs=len(runs_data),
                runs=runs_data,
                message=f"Successfully fetched {len(runs_data)} run(s)"
            )

        # Encrypt response using external API
        try:
            encrypted_response = encrypt_data(response_data.model_dump())
            return EncryptedResponse(data=encrypted_response)
        except ValueError as e:
            raise HTTPException(status_code=500, detail=f"Failed to encrypt response: {str(e)}")

    except wandb.errors.AuthenticationError:
        raise HTTPException(status_code=401, detail="Invalid W&B API key")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching W&B data: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "environment": {
            "wandb_api_key_set": bool(os.getenv("WANDB_API_KEY") or os.environ.get("WANDB_API_KEY")),
            "encryption_api_configured": bool(ENCRYPTION_API_URL),
            "decryption_api_configured": bool(DECRYPTION_API_URL)
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)