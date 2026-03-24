def recommend_action(customer):

    if customer['tenure'] < 6:
        return "Provide onboarding support"

    elif customer['MonthlyCharges'] > 80:
        return "Offer discount or cheaper plan"

    elif customer['Contract'] == 0:
        return "Encourage long-term subscription"

    else:
        return "Customer is stable"