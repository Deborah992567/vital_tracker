from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import sessionmaker, declarative_base, relationship, Session
from pydantic import BaseModel, EmailStr
from passlib.context import CryptContext
from datetime import datetime, timedelta
from jose import jwt
import statistics

# ---------------- CONFIG ---------------- #
DATABASE_URL = "postgresql://postgres:Echolacc11@localhost:5432/vitals"
JWT_SECRET = "fghhrnskmsdd"
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 10

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ---------------- MODELS ---------------- #
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=True)
    vitals = relationship("Vital", back_populates="user")

class Vital(Base):
    __tablename__ = "vitals"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    vital_type = Column(String, nullable=False)   # e.g. heart_rate
    value = Column(Float, nullable=False)
    unit = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    anomaly = Column(Boolean, default=False)
    anomaly_score = Column(Float, nullable=True)
    user = relationship("User", back_populates="vitals")

Base.metadata.create_all(bind=engine)

# ---------------- AUTH ---------------- #
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

def get_password_hash(password: str):
    return pwd_context.hash(password)

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def create_access_token(data: dict, expires_delta: int = ACCESS_TOKEN_EXPIRE_MINUTES):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=expires_delta)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, JWT_SECRET, algorithm=JWT_ALGORITHM)

def get_current_user(token: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(token.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload.get("sub"))
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

# ---------------- SCHEMAS ---------------- #
class UserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: str | None = None

class UserOut(BaseModel):
    id: int
    email: EmailStr
    full_name: str | None
    class Config: orm_mode = True

class Token(BaseModel):
    access_token: str
    token_type: str

class VitalCreate(BaseModel):
    vital_type: str
    value: float
    unit: str | None = None

class VitalOut(BaseModel):
    id: int
    vital_type: str
    value: float
    unit: str | None
    timestamp: datetime
    anomaly: bool
    anomaly_score: float | None
    class Config: orm_mode = True

class DashboardOut(BaseModel):
    last_heart_rate: str | None
    last_bp: str | None
    anomaly_count: int

# ---------------- AI ANOMALY DETECTION ---------------- #
def detect_anomaly(db: Session, user_id: int, vital_type: str, new_value: float):
    # Get all vitals of the same type (case insensitive)
    history = db.query(Vital).filter(
        Vital.user_id == user_id, 
        Vital.vital_type.ilike(f"%{vital_type}%")
    ).all()
    values = [v.value for v in history]
    
    # Need at least 2 values for basic anomaly detection
    if len(values) < 2:
        return False, None
    
    # For small datasets, use simpler range-based detection
    if len(values) < 5:
        # Use interquartile range for small datasets
        sorted_values = sorted(values)
        q1_idx = len(sorted_values) // 4
        q3_idx = 3 * len(sorted_values) // 4
        q1 = sorted_values[q1_idx] if q1_idx < len(sorted_values) else sorted_values[0]
        q3 = sorted_values[q3_idx] if q3_idx < len(sorted_values) else sorted_values[-1]
        iqr = q3 - q1
        
        # Anomaly if value is outside 1.5 * IQR from Q1 or Q3
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        is_anomaly = new_value < lower_bound or new_value > upper_bound
        
        # Calculate a simple score
        if is_anomaly:
            if new_value < lower_bound:
                score = (lower_bound - new_value) / (q1 - lower_bound) if q1 != lower_bound else 1
            else:
                score = (new_value - upper_bound) / (upper_bound - q3) if upper_bound != q3 else 1
        else:
            score = 0
            
        return is_anomaly, score
    
    # For larger datasets, use z-score method
    mean = statistics.mean(values)
    stdev = statistics.pstdev(values)
    if stdev == 0:
        return False, None
    z_score = (new_value - mean) / stdev
    return abs(z_score) > 2, z_score

# ---------------- APP ---------------- #
app = FastAPI(title="Vital Tracker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # frontend can talk
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- ROUTES ---------------- #
@app.post("/register", response_model=UserOut)
def register(user: UserCreate, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == user.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    new_user = User(email=user.email, hashed_password=get_password_hash(user.password), full_name=user.full_name)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.post("/login", response_model=Token)
def login(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if not db_user or not verify_password(user.password, db_user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token({"sub": str(db_user.id)})
    return {"access_token": token, "token_type": "bearer"}

@app.post("/vitals", response_model=VitalOut)
def add_vital(vital: VitalCreate, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    anomaly, score = detect_anomaly(db, current_user.id, vital.vital_type, vital.value)
    new_vital = Vital(
        user_id=current_user.id,
        vital_type=vital.vital_type,
        value=vital.value,
        unit=vital.unit,
        anomaly=anomaly,
        anomaly_score=score
    )
    db.add(new_vital)
    db.commit()
    db.refresh(new_vital)
    return new_vital

@app.get("/vitals", response_model=list[VitalOut])
def get_vitals(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.query(Vital).filter(Vital.user_id == current_user.id).order_by(Vital.timestamp.desc()).all()

@app.get("/dashboard", response_model=DashboardOut)
def dashboard(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Fetch all vitals for current user
    vitals = db.query(Vital).filter(Vital.user_id == current_user.id).order_by(Vital.timestamp.asc()).all()
    
    # Count anomalies
    anomaly_count = sum(1 for v in vitals if v.anomaly)
    
    # Last Heart Rate - case insensitive matching
    heart_rate_variants = ["heart_rate", "heart rate", "heartrate", "hr", "pulse"]
    last_hr_vital = None
    for variant in heart_rate_variants:
        last_hr_vital = next((v for v in reversed(vitals) if v.vital_type.lower().replace(" ", "_") == variant.replace(" ", "_")), None)
        if last_hr_vital:
            break
    
    last_hr = f"{last_hr_vital.value} {last_hr_vital.unit}" if last_hr_vital else None

    # Last BP - look for blood pressure variants
    bp_variants = ["blood_pressure", "blood pressure", "bp", "pressure"]
    bp_vitals = []
    for variant in bp_variants:
        bp_vitals.extend([v for v in reversed(vitals) if variant in v.vital_type.lower()])
    
    # Get the most recent BP reading
    last_bp = None
    if bp_vitals:
        latest_bp = bp_vitals[0]  # Most recent BP vital
        last_bp = f"{latest_bp.value} {latest_bp.unit}"

    return {
        "last_heart_rate": last_hr,
        "last_bp": last_bp,
        "anomaly_count": anomaly_count
    }
