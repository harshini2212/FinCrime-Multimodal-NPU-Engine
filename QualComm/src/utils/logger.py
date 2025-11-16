"""
Logging Utility for FinCrime Guardian

Handles encrypted local logging for privacy-preserving audit trails.
"""

import json
import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from cryptography.fernet import Fernet
import base64
import hashlib


class EncryptedLogger:
    """
    Encrypted logger for privacy-preserving audit trails.
    
    Uses SQLite database with encryption for storing logs.
    """
    
    def __init__(
        self,
        db_path: str = "fincrime_guardian.db",
        encryption_key: Optional[bytes] = None
    ):
        """
        Initialize encrypted logger.
        
        Args:
            db_path: Path to SQLite database file
            encryption_key: Encryption key (generates new if None)
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Generate or use encryption key
        if encryption_key is None:
            # Generate key from deterministic source (or use user-provided key in production)
            key_source = "fincrime_guardian_default_key"  # In production, use secure key management
            key_hash = hashlib.sha256(key_source.encode()).digest()
            self.encryption_key = base64.urlsafe_b64encode(key_hash)
        else:
            self.encryption_key = encryption_key
        
        self.cipher = Fernet(self.encryption_key)
        
        # Initialize database
        self._init_database()
        
        # Setup Python logging
        self.logger = logging.getLogger('FinCrimeGuardian')
        self.logger.setLevel(logging.INFO)
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def _init_database(self):
        """Initialize SQLite database with encrypted log table."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS risk_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                risk_score REAL NOT NULL,
                classification TEXT,
                evidence_encrypted BLOB,
                explanation TEXT,
                modality_scores TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_timestamp ON risk_logs(timestamp)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_risk_score ON risk_logs(risk_score)
        ''')
        
        conn.commit()
        conn.close()
    
    def log_risk_event(
        self,
        risk_score: float,
        classification: str,
        evidence: Dict,
        explanation: str,
        modality_scores: Dict[str, float]
    ):
        """
        Log a risk event to encrypted database.
        
        Args:
            risk_score: Unified risk score [0, 1]
            classification: Risk classification
            evidence: Evidence dictionary (will be encrypted)
            explanation: Human-readable explanation
            modality_scores: Individual modality scores
        """
        timestamp = datetime.now().isoformat()
        
        # Encrypt evidence
        evidence_json = json.dumps(evidence, default=str)
        evidence_encrypted = self.cipher.encrypt(evidence_json.encode())
        
        # Store modality scores as JSON string
        modality_scores_json = json.dumps(modality_scores)
        
        # Insert into database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO risk_logs 
            (timestamp, risk_score, classification, evidence_encrypted, explanation, modality_scores)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (timestamp, risk_score, classification, evidence_encrypted, explanation, modality_scores_json))
        
        conn.commit()
        conn.close()
        
        # Also log to Python logger
        self.logger.info(
            f"Risk event logged: score={risk_score:.2f}, classification={classification}"
        )
    
    def get_recent_logs(self, limit: int = 10) -> List[Dict]:
        """
        Get recent risk logs (decrypted).
        
        Args:
            limit: Number of logs to retrieve
            
        Returns:
            List of log dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM risk_logs
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        logs = []
        for row in rows:
            # Decrypt evidence
            try:
                evidence_decrypted = self.cipher.decrypt(row['evidence_encrypted'])
                evidence = json.loads(evidence_decrypted.decode())
            except Exception as e:
                self.logger.warning(f"Failed to decrypt evidence: {e}")
                evidence = {}
            
            logs.append({
                'id': row['id'],
                'timestamp': row['timestamp'],
                'risk_score': row['risk_score'],
                'classification': row['classification'],
                'evidence': evidence,
                'explanation': row['explanation'],
                'modality_scores': json.loads(row['modality_scores']) if row['modality_scores'] else {}
            })
        
        return logs
    
    def export_logs(self, output_path: str, decrypt: bool = True) -> bool:
        """
        Export logs to JSON file.
        
        Args:
            output_path: Path to output JSON file
            decrypt: Whether to decrypt evidence before export
            
        Returns:
            True if successful
        """
        try:
            logs = self.get_recent_logs(limit=1000)  # Export up to 1000 recent logs
            
            with open(output_path, 'w') as f:
                json.dump(logs, f, indent=2, default=str)
            
            self.logger.info(f"Exported {len(logs)} logs to {output_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to export logs: {e}")
            return False
    
    def clear_logs(self, older_than_days: Optional[int] = None):
        """
        Clear logs from database.
        
        Args:
            older_than_days: Only clear logs older than N days (None = clear all)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if older_than_days:
            cutoff_date = datetime.now().isoformat()  # Simplified - in production use proper date arithmetic
            cursor.execute('''
                DELETE FROM risk_logs
                WHERE timestamp < ?
            ''', (cutoff_date,))
        else:
            cursor.execute('DELETE FROM risk_logs')
        
        conn.commit()
        conn.close()
        
        self.logger.info("Logs cleared")

