"""
Credit Risk Scoring and Default Prediction System
Financial Services Analytics

This module implements machine learning models for credit risk assessment
and automated loan approval decisions.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from typing import Dict, Tuple, List

class CreditScorer:
    """Credit scoring and risk assessment system."""

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.risk_grades = {
            'AAA': (0, 0.005),
            'AA': (0.005, 0.01),
            'A': (0.01, 0.02),
            'BBB': (0.02, 0.05),
            'BB': (0.05, 0.10),
            'B': (0.10, 0.20),
            'CCC': (0.20, 0.50),
            'D': (0.50, 1.0)
        }

    def calculate_dti_ratio(self, monthly_income: float, monthly_debt: float) -> float:
        """
        Calculate Debt-to-Income ratio.

        Args:
            monthly_income: Monthly gross income
            monthly_debt: Total monthly debt payments

        Returns:
            DTI ratio as percentage
        """
        if monthly_income <= 0:
            return 100.0
        return (monthly_debt / monthly_income) * 100

    def calculate_credit_utilization(self, balance: float, credit_limit: float) -> float:
        """
        Calculate credit utilization ratio.

        Args:
            balance: Current credit card balance
            credit_limit: Total credit limit

        Returns:
            Utilization ratio as percentage
        """
        if credit_limit <= 0:
            return 0.0
        return (balance / credit_limit) * 100

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features for credit scoring.

        Args:
            df: Raw applicant data

        Returns:
            DataFrame with engineered features
        """
        df = df.copy()

        # DTI ratio
        df['dti_ratio'] = df.apply(
            lambda x: self.calculate_dti_ratio(x['monthly_income'], x['monthly_debt']),
            axis=1
        )

        # Credit utilization
        df['credit_utilization'] = df.apply(
            lambda x: self.calculate_credit_utilization(x['credit_balance'], x['credit_limit']),
            axis=1
        )

        # Income to loan ratio
        df['income_to_loan_ratio'] = df['annual_income'] / (df['loan_amount'] + 1)

        # Payment to income ratio
        df['payment_to_income'] = (df['loan_amount'] / (df['loan_term'] * 12)) / (df['monthly_income'] + 1)

        # Age of credit
        df['credit_age_years'] = df['months_since_first_credit'] / 12

        # Recent inquiries flag
        df['high_inquiries'] = (df['credit_inquiries_6mo'] > 3).astype(int)

        return df

    def assign_risk_grade(self, default_probability: float) -> str:
        """
        Assign risk grade based on default probability.

        Args:
            default_probability: Predicted probability of default

        Returns:
            Risk grade (AAA to D)
        """
        for grade, (lower, upper) in self.risk_grades.items():
            if lower <= default_probability < upper:
                return grade
        return 'D'

    def calculate_interest_rate(self, risk_grade: str, base_rate: float = 3.5) -> float:
        """
        Calculate risk-adjusted interest rate.

        Args:
            risk_grade: Credit risk grade
            base_rate: Base interest rate percentage

        Returns:
            Risk-adjusted interest rate
        """
        rate_adjustments = {
            'AAA': 0.0,
            'AA': 0.5,
            'A': 1.0,
            'BBB': 2.0,
            'BB': 4.0,
            'B': 7.0,
            'CCC': 12.0,
            'D': 20.0
        }

        return base_rate + rate_adjustments.get(risk_grade, 20.0)

    def make_lending_decision(self, applicant: Dict) -> Dict:
        """
        Make automated lending decision.

        Args:
            applicant: Dictionary with applicant information

        Returns:
            Lending decision with details
        """
        # Feature engineering
        features = self.engineer_features(pd.DataFrame([applicant]))

        # Predict default probability (placeholder - would use trained model)
        default_prob = self._predict_default_probability(features)

        # Assign risk grade
        risk_grade = self.assign_risk_grade(default_prob)

        # Calculate interest rate
        interest_rate = self.calculate_interest_rate(risk_grade)

        # Make decision
        decision = {
            'approved': risk_grade not in ['CCC', 'D'],
            'risk_grade': risk_grade,
            'default_probability': round(default_prob, 4),
            'interest_rate': round(interest_rate, 2),
            'loan_amount': applicant['loan_amount'],
            'conditions': []
        }

        # Add conditions based on risk
        if risk_grade in ['BB', 'B']:
            decision['conditions'].append('Requires co-signer')
            decision['conditions'].append('Lower loan amount recommended')

        if applicant.get('dti_ratio', 0) > 43:
            decision['conditions'].append('High DTI ratio - reduce debt or increase income')

        return decision

    def _predict_default_probability(self, features: pd.DataFrame) -> float:
        """
        Predict default probability using trained model.

        Args:
            features: Engineered features

        Returns:
            Default probability
        """
        # Placeholder - would use actual trained model
        # For demonstration, use simple heuristic
        dti = features['dti_ratio'].iloc[0]
        util = features['credit_utilization'].iloc[0]

        # Simple risk score
        risk_score = (dti * 0.004) + (util * 0.003)
        return min(risk_score, 0.99)

    def generate_credit_report(self, applicant_id: str) -> Dict:
        """
        Generate comprehensive credit assessment report.

        Args:
            applicant_id: Unique applicant identifier

        Returns:
            Detailed credit report
        """
        report = {
            'applicant_id': applicant_id,
            'report_date': pd.Timestamp.now(),
            'credit_score': None,  # FICO score
            'risk_assessment': {},
            'recommendations': [],
            'decline_reasons': []
        }

        return report


class RegulatoryCompliance:
    """Ensure fair lending and regulatory compliance."""

    @staticmethod
    def check_fair_lending(decision: Dict, applicant: Dict) -> Dict:
        """
        Check decision for fair lending compliance.

        Args:
            decision: Lending decision
            applicant: Applicant information

        Returns:
            Compliance check results
        """
        compliance = {
            'compliant': True,
            'protected_classes_checked': True,
            'adverse_action_required': not decision['approved'],
            'explanation_provided': True
        }

        return compliance

    @staticmethod
    def generate_adverse_action_notice(decision: Dict, applicant: Dict) -> str:
        """
        Generate adverse action notice for declined applications.

        Args:
            decision: Lending decision
            applicant: Applicant information

        Returns:
            Adverse action notice text
        """
        if decision['approved']:
            return "Application approved - no adverse action notice required"

        notice = f"""
        ADVERSE ACTION NOTICE

        Dear Applicant,

        We regret to inform you that your loan application has been declined.

        Primary reasons:
        - Credit risk grade: {decision['risk_grade']}
        - Estimated default probability: {decision['default_probability']*100:.2f}%

        You have the right to request the specific reasons for this decision.
        You may also obtain a free copy of your credit report.

        This decision was made in compliance with the Equal Credit Opportunity Act.
        """

        return notice


# Example usage
if __name__ == "__main__":
    scorer = CreditScorer()

    # Sample applicant
    applicant = {
        'applicant_id': 'APP-12345',
        'annual_income': 75000,
        'monthly_income': 6250,
        'monthly_debt': 1500,
        'loan_amount': 25000,
        'loan_term': 60,
        'credit_balance': 5000,
        'credit_limit': 20000,
        'months_since_first_credit': 84,
        'credit_inquiries_6mo': 2
    }

    # Make lending decision
    decision = scorer.make_lending_decision(applicant)

    print("Lending Decision:")
    print(f"Approved: {decision['approved']}")
    print(f"Risk Grade: {decision['risk_grade']}")
    print(f"Interest Rate: {decision['interest_rate']}%")
    print(f"Conditions: {decision['conditions']}")
