"""
BizFlow AI - an AI-powered business assistant for small businesses.

Tools used: Python, Streamlit (UI), Groq free LLM (AI), SQLite (storage).
Run locally with:  streamlit run app.py
"""

import json
import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st
from groq import Groq

# ------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------
MODEL_NAME = "openai/gpt-oss-20b"     # free Groq model (change here if Groq retires it)
DB_FILE = "bizflow.db"                # SQLite file created automatically

AVAILABILITY_OPTIONS = ["In stock", "Limited stock", "Out of stock"]
ORDER_STATUS_OPTIONS = ["Pending", "Completed", "Cancelled"]
PAYMENT_STATUS_OPTIONS = ["Pending", "Paid"]

st.set_page_config(page_title="BizFlow AI", page_icon="💼", layout="wide")

# A little CSS so the app looks like a business dashboard
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background: rgba(79, 110, 247, 0.08);
        border: 1px solid rgba(79, 110, 247, 0.3);
        padding: 14px 16px;
        border-radius: 12px;
    }
    .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# DATABASE (SQLite)
# ------------------------------------------------------------------
def run_query(sql, params=(), fetch=False):
    """Run one SQL command. If fetch=True, return all rows."""
    connection = sqlite3.connect(DB_FILE)
    try:
        cursor = connection.execute(sql, params)
        connection.commit()
        if fetch:
            return cursor.fetchall()
        return None
    finally:
        connection.close()


def read_table(sql, params=()):
    """Run a SELECT and return the result as a pandas table."""
    connection = sqlite3.connect(DB_FILE)
    try:
        return pd.read_sql_query(sql, connection, params=params)
    finally:
        connection.close()


def init_db():
    """Create the tables the first time the app runs."""
    run_query(
        """CREATE TABLE IF NOT EXISTS profile (
            id INTEGER PRIMARY KEY,
            business_name TEXT, description TEXT, currency TEXT,
            delivery_charges TEXT, delivery_areas TEXT,
            payment_methods TEXT, return_policy TEXT)"""
    )
    run_query(
        """CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, price REAL, availability TEXT)"""
    )
    run_query(
        """CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_name TEXT, contact TEXT, product TEXT,
            quantity INTEGER, size TEXT, address TEXT, total REAL,
            order_status TEXT, payment_status TEXT, created_at TEXT)"""
    )
    run_query(
        """CREATE TABLE IF NOT EXISTS enquiries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_name TEXT, contact TEXT, message TEXT, reply TEXT,
            status TEXT, created_at TEXT)"""
    )


init_db()

PROFILE_KEYS = [
    "business_name", "description", "currency",
    "delivery_charges", "delivery_areas", "payment_methods", "return_policy",
]


def load_profile():
    rows = run_query(
        "SELECT " + ", ".join(PROFILE_KEYS) + " FROM profile WHERE id = 1", fetch=True
    )
    if rows:
        profile = dict(zip(PROFILE_KEYS, rows[0]))
        return {key: (value or "") for key, value in profile.items()}
    return {key: "" for key in PROFILE_KEYS}


def load_products():
    products = read_table("SELECT name, price, availability FROM products ORDER BY id")
    products["name"] = products["name"].astype(str)
    products["price"] = products["price"].astype(float)
    products["availability"] = products["availability"].astype(str)
    return products


def load_orders():
    return read_table(
        """SELECT id, customer_name, contact, product, quantity, size, address,
                  total, order_status, payment_status, created_at
           FROM orders ORDER BY id DESC"""
    )


def load_enquiries():
    return read_table(
        """SELECT id, customer_name, contact, message, reply, status, created_at
           FROM enquiries ORDER BY id DESC"""
    )


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def find_price(product_name):
    """Look up a product price from the catalogue. Returns None if not found."""
    products = load_products()
    for _, row in products.iterrows():
        if row["name"].strip().lower() == product_name.strip().lower():
            return row["price"]
    return None


def profile_is_ready():
    profile = load_profile()
    products = load_products()
    return profile["business_name"].strip() != "" and len(products) > 0


def build_business_info():
    """Turn the saved profile + products into plain text for the AI."""
    profile = load_profile()
    products = load_products()
    currency = profile["currency"] or "PKR"

    def value_or_missing(text):
        return text.strip() if text.strip() else "Not provided"

    lines = [
        "Business name: " + value_or_missing(profile["business_name"]),
        "Description: " + value_or_missing(profile["description"]),
        "Delivery charges: " + value_or_missing(profile["delivery_charges"]),
        "Delivery areas: " + value_or_missing(profile["delivery_areas"]),
        "Payment methods: " + value_or_missing(profile["payment_methods"]),
        "Return and exchange policy: " + value_or_missing(profile["return_policy"]),
        "Products:",
    ]
    if products.empty:
        lines.append("- No products added")
    for _, row in products.iterrows():
        lines.append(f"- {row['name']} | Price: {row['price']:.0f} {currency} | {row['availability']}")
    return "\n".join(lines)


# ------------------------------------------------------------------
# AI (Groq)
# ------------------------------------------------------------------
def get_api_key():
    """Read the key from Streamlit Secrets (never written in the code)."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def ask_groq(system_prompt, user_prompt, json_mode=False):
    """Send a prompt to Groq. Returns (answer, error_message)."""
    api_key = get_api_key()
    if not api_key:
        return None, "Groq API key not found. Add GROQ_API_KEY in Streamlit Secrets (see the setup guide)."
    try:
        client = Groq(api_key=api_key)
        options = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2 if json_mode else 0.5,
        }
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**options)
        except Exception:
            if not json_mode:
                raise
            # Some models do not support JSON mode, so try again without it
            options.pop("response_format")
            response = client.chat.completions.create(**options)
        return (response.choices[0].message.content or "").strip(), None
    except Exception as error:
        return None, f"AI request failed: {error}"


def language_rule(choice):
    if choice == "English":
        return "Write the message in English."
    if choice == "Urdu":
        return "Write the message in Urdu script."
    if choice == "Roman Urdu":
        return "Write the message in Roman Urdu (Urdu written with English letters)."
    return "Reply in the same language the customer used (English, Urdu, or Roman Urdu)."


def parse_json(text):
    """Turn the AI's answer into a Python dictionary. Returns None if it fails."""
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
    return None


# ------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------------
PAGE_ICONS = {
    "Dashboard": "🏠",
    "Business Profile": "🏢",
    "Customer Support": "💬",
    "Order Extraction": "📝",
    "Orders": "📦",
    "Payments": "💳",
    "Follow-ups": "🔔",
    "Insights": "📊",
}

st.sidebar.title("💼 BizFlow AI")
st.sidebar.caption("Your virtual AI employee")
page = st.sidebar.radio(
    "Navigation",
    list(PAGE_ICONS.keys()),
    format_func=lambda name: f"{PAGE_ICONS[name]}  {name}",
)
st.sidebar.divider()
if get_api_key():
    st.sidebar.success("Groq API key found")
else:
    st.sidebar.error("Groq API key missing")


# ------------------------------------------------------------------
# PAGE: DASHBOARD
# ------------------------------------------------------------------
if page == "Dashboard":
    st.title("🏠 Dashboard")
    st.caption("A quick overview of your business.")

    if not get_api_key():
        st.warning("Add your GROQ_API_KEY in Streamlit Secrets to turn on the AI features.")
    if not profile_is_ready():
        st.info("Start by filling in the **Business Profile** page (business name and at least one product).")

    orders = load_orders()
    enquiries = load_enquiries()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total orders", len(orders))
    col2.metric("Pending orders", int((orders["order_status"] == "Pending").sum()))
    col3.metric("Completed orders", int((orders["order_status"] == "Completed").sum()))
    unpaid = orders[(orders["payment_status"] == "Pending") & (orders["order_status"] != "Cancelled")]
    col4.metric("Pending payments", len(unpaid))

    col5, col6 = st.columns(2)
    col5.metric("Open enquiries", int((enquiries["status"] == "Open").sum()))
    col6.metric("Products in catalogue", len(load_products()))

    st.subheader("Recent orders")
    if orders.empty:
        st.write("No orders yet. Use **Order Extraction** to add your first order.")
    else:
        st.dataframe(
            orders.head(5)[["id", "customer_name", "product", "quantity", "order_status", "payment_status"]],
            use_container_width=True,
            hide_index=True,
        )


# ------------------------------------------------------------------
# PAGE: BUSINESS PROFILE
# ------------------------------------------------------------------
elif page == "Business Profile":
    st.title("🏢 Business Profile")
    st.caption("The AI only uses the information you save here. It will never invent prices or policies.")

    profile = load_profile()

    st.subheader("Business details")
    with st.form("profile_form"):
        business_name = st.text_input("Business name", value=profile["business_name"])
        description = st.text_area("Business description", value=profile["description"])
        currency = st.text_input("Currency", value=profile["currency"] or "PKR")
        delivery_charges = st.text_input(
            "Delivery charges", value=profile["delivery_charges"],
            placeholder="e.g. 200 PKR in Lahore, 350 PKR in other cities",
        )
        delivery_areas = st.text_input(
            "Delivery areas", value=profile["delivery_areas"],
            placeholder="e.g. Lahore, Islamabad, Karachi",
        )
        payment_methods = st.text_input(
            "Payment methods", value=profile["payment_methods"],
            placeholder="e.g. Cash on delivery, Easypaisa, bank transfer",
        )
        return_policy = st.text_area("Return and exchange policy", value=profile["return_policy"])
        save_profile = st.form_submit_button("Save business details")

    if save_profile:
        if business_name.strip() == "":
            st.error("Please enter a business name.")
        else:
            run_query(
                """INSERT OR REPLACE INTO profile
                   (id, business_name, description, currency, delivery_charges,
                    delivery_areas, payment_methods, return_policy)
                   VALUES (1, ?, ?, ?, ?, ?, ?, ?)""",
                (business_name.strip(), description.strip(), currency.strip(),
                 delivery_charges.strip(), delivery_areas.strip(),
                 payment_methods.strip(), return_policy.strip()),
            )
            st.success("Business details saved.")

    st.subheader("Products and prices")
    st.caption("Click the empty row at the bottom to add a product. Select a row and press Delete to remove it.")
    products_table = st.data_editor(
        load_products(),
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="product_editor",
        column_config={
            "name": st.column_config.TextColumn("Product name"),
            "price": st.column_config.NumberColumn("Price", min_value=0.0, step=1.0),
            "availability": st.column_config.SelectboxColumn("Availability", options=AVAILABILITY_OPTIONS),
        },
    )

    if st.button("Save products"):
        rows_to_save = []
        incomplete = []
        for _, row in products_table.iterrows():
            name = str(row["name"]).strip() if pd.notna(row["name"]) else ""
            if name == "" or name == "None":
                continue
            if pd.isna(row["price"]) or pd.isna(row["availability"]) or row["availability"] in ("None", "nan"):
                incomplete.append(name)
                continue
            rows_to_save.append((name, float(row["price"]), row["availability"]))

        if incomplete:
            st.error("Please add a price and availability for: " + ", ".join(incomplete))
        else:
            run_query("DELETE FROM products")
            for item in rows_to_save:
                run_query("INSERT INTO products (name, price, availability) VALUES (?, ?, ?)", item)
            st.success(f"Saved {len(rows_to_save)} product(s).")
            st.rerun()


# ------------------------------------------------------------------
# PAGE: CUSTOMER SUPPORT
# ------------------------------------------------------------------
elif page == "Customer Support":
    st.title("💬 AI Customer Support")
    st.caption("Paste a customer message, let the AI write a reply, then review it before sending.")

    if st.session_state.get("enquiry_saved"):
        st.success(st.session_state.pop("enquiry_saved"))

    customer_name = st.text_input("Customer name (optional)")
    customer_contact = st.text_input("Customer contact (optional)")
    language_choice = st.selectbox(
        "Reply language", ["Same as customer message", "English", "Urdu", "Roman Urdu"]
    )
    customer_message = st.text_area("Customer message", height=150,
                                    placeholder="e.g. Salam, kya blue hoodie available hai? Price kya hai?")

    if st.button("Generate reply", type="primary"):
        if customer_message.strip() == "":
            st.warning("Please enter the customer's message first.")
        elif not profile_is_ready():
            st.warning("Please fill in your Business Profile and add products first.")
        else:
            system_prompt = (
                "You are a friendly customer support assistant for a small business.\n"
                "Use ONLY the business information below. Never invent prices, availability, "
                "delivery details or policies. If the customer asks about something that is not "
                "in the business information, politely say the owner will confirm it.\n"
                "Keep the reply short, polite and helpful. Return only the reply text.\n"
                + language_rule(language_choice)
                + "\n\nBUSINESS INFORMATION:\n" + build_business_info()
            )
            with st.spinner("Writing reply..."):
                reply, error = ask_groq(system_prompt, customer_message)
            if error:
                st.error(error)
            else:
                st.session_state["draft_reply"] = reply

    if "draft_reply" in st.session_state:
        st.subheader("Review and edit the reply")
        final_reply = st.text_area("AI reply (you can edit it)", value=st.session_state["draft_reply"], height=200)
        st.caption("Copy this reply and send it to your customer on WhatsApp or Instagram.")
        if st.button("Save this enquiry"):
            if customer_message.strip() == "":
                st.warning("The customer message is empty.")
            else:
                run_query(
                    """INSERT INTO enquiries (customer_name, contact, message, reply, status, created_at)
                       VALUES (?, ?, ?, ?, 'Open', ?)""",
                    (customer_name.strip() or "Unknown", customer_contact.strip(),
                     customer_message.strip(), final_reply.strip(), now_text()),
                )
                st.session_state.pop("draft_reply", None)
                st.session_state["enquiry_saved"] = "Enquiry saved. You can follow up on it later."
                st.rerun()


# ------------------------------------------------------------------
# PAGE: ORDER EXTRACTION
# ------------------------------------------------------------------
elif page == "Order Extraction":
    st.title("📝 Smart Order Extraction")
    st.caption("Paste a customer message. The AI finds the order details. You review them, then save.")

    if st.session_state.get("order_saved"):
        st.success(st.session_state.pop("order_saved"))

    order_message = st.text_area("Customer message with order", height=150,
                                 placeholder="e.g. Hi, I am Ali. Please send 2 black hoodies size L to House 5, Model Town Lahore. 0300-1234567")

    if st.button("Extract order details", type="primary"):
        if order_message.strip() == "":
            st.warning("Please paste a customer message first.")
        else:
            products = load_products()
            product_names = ", ".join(products["name"].tolist()) if not products.empty else "none"
            system_prompt = (
                "Extract order details from the customer message (it may be in English, Urdu or Roman Urdu).\n"
                "Return ONLY a JSON object with exactly these keys: "
                "customer_name, product, quantity, size, contact, address.\n"
                "Rules: use an empty string \"\" for anything not mentioned. quantity must be a number "
                "(use 1 if not mentioned). Never guess or invent details. "
                "Write values using English letters. "
                f"If the product clearly matches one of these catalogue products, use that exact name: {product_names}."
            )
            with st.spinner("Reading the message..."):
                answer, error = ask_groq(system_prompt, order_message, json_mode=True)
            if error:
                st.error(error)
            else:
                data = parse_json(answer)
                if not isinstance(data, dict):
                    st.error("The AI answer could not be read. Please try again.")
                else:
                    try:
                        quantity = max(1, int(float(data.get("quantity") or 1)))
                    except (ValueError, TypeError):
                        quantity = 1
                    st.session_state["extracted"] = {
                        "customer_name": str(data.get("customer_name") or ""),
                        "product": str(data.get("product") or ""),
                        "quantity": quantity,
                        "size": str(data.get("size") or ""),
                        "contact": str(data.get("contact") or ""),
                        "address": str(data.get("address") or ""),
                    }

    if "extracted" in st.session_state:
        data = st.session_state["extracted"]
        st.subheader("Review the extracted order")
        if data["product"] and find_price(data["product"]) is None:
            st.warning("This product is not in your catalogue, so the total price cannot be calculated.")

        with st.form("order_form"):
            left, right = st.columns(2)
            with left:
                name = st.text_input("Customer name", value=data["customer_name"])
                product = st.text_input("Product", value=data["product"])
                quantity = st.number_input("Quantity", min_value=1, value=data["quantity"], step=1)
            with right:
                size = st.text_input("Size", value=data["size"])
                contact = st.text_input("Contact", value=data["contact"])
            address = st.text_area("Delivery address", value=data["address"])
            save_order = st.form_submit_button("Save order")

        if save_order:
            if name.strip() == "" or product.strip() == "":
                st.error("Customer name and product are required.")
            else:
                price = find_price(product)
                total = price * int(quantity) if price is not None else None
                run_query(
                    """INSERT INTO orders (customer_name, contact, product, quantity, size, address,
                                           total, order_status, payment_status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'Pending', 'Pending', ?)""",
                    (name.strip(), contact.strip(), product.strip(), int(quantity),
                     size.strip(), address.strip(), total, now_text()),
                )
                st.session_state.pop("extracted", None)
                st.session_state["order_saved"] = "Order saved. You can manage it in the Orders page."
                st.rerun()


# ------------------------------------------------------------------
# PAGE: ORDERS
# ------------------------------------------------------------------
elif page == "Orders":
    st.title("📦 Order Management")

    orders = load_orders()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total orders", len(orders))
    col2.metric("Pending orders", int((orders["order_status"] == "Pending").sum()))
    col3.metric("Completed orders", int((orders["order_status"] == "Completed").sum()))

    if orders.empty:
        st.info("No orders yet. Add one from the Order Extraction page.")
    else:
        status_filter = st.selectbox("Show orders", ["All"] + ORDER_STATUS_OPTIONS)
        shown = orders if status_filter == "All" else orders[orders["order_status"] == status_filter]
        st.dataframe(
            shown.rename(columns={
                "id": "Order #", "customer_name": "Customer", "contact": "Contact",
                "product": "Product", "quantity": "Qty", "size": "Size", "address": "Address",
                "total": "Total", "order_status": "Order status",
                "payment_status": "Payment", "created_at": "Created",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Update an order")
        order_ids = orders["id"].tolist()
        selected_id = st.selectbox(
            "Choose order",
            order_ids,
            format_func=lambda oid: "#{} - {} - {}".format(
                oid,
                orders.loc[orders["id"] == oid, "customer_name"].iloc[0],
                orders.loc[orders["id"] == oid, "product"].iloc[0],
            ),
        )
        selected = orders[orders["id"] == selected_id].iloc[0]
        col_a, col_b = st.columns(2)
        new_order_status = col_a.selectbox(
            "Order status", ORDER_STATUS_OPTIONS,
            index=ORDER_STATUS_OPTIONS.index(selected["order_status"]),
        )
        new_payment_status = col_b.selectbox(
            "Payment status", PAYMENT_STATUS_OPTIONS,
            index=PAYMENT_STATUS_OPTIONS.index(selected["payment_status"]),
        )
        if st.button("Update order"):
            run_query(
                "UPDATE orders SET order_status = ?, payment_status = ? WHERE id = ?",
                (new_order_status, new_payment_status, int(selected_id)),
            )
            st.success("Order updated.")
            st.rerun()


# ------------------------------------------------------------------
# PAGE: PAYMENTS
# ------------------------------------------------------------------
elif page == "Payments":
    st.title("💳 Payment Tracking")

    orders = load_orders()
    active_orders = orders[orders["order_status"] != "Cancelled"]
    unpaid = active_orders[active_orders["payment_status"] == "Pending"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Orders with pending payment", len(unpaid))
    col2.metric("Paid orders", int((active_orders["payment_status"] == "Paid").sum()))
    col3.metric("Pending amount (known totals)", f"{unpaid['total'].sum():,.0f}")

    st.subheader("Orders waiting for payment")
    if unpaid.empty:
        st.success("No pending payments. Great!")
    else:
        st.dataframe(
            unpaid[["id", "customer_name", "contact", "product", "quantity", "total"]].rename(columns={
                "id": "Order #", "customer_name": "Customer", "contact": "Contact",
                "product": "Product", "quantity": "Qty", "total": "Total",
            }),
            use_container_width=True,
            hide_index=True,
        )

    if not active_orders.empty:
        st.subheader("Mark payment as paid or pending")
        pay_id = st.selectbox(
            "Choose order",
            active_orders["id"].tolist(),
            format_func=lambda oid: "#{} - {} ({})".format(
                oid,
                active_orders.loc[active_orders["id"] == oid, "customer_name"].iloc[0],
                active_orders.loc[active_orders["id"] == oid, "payment_status"].iloc[0],
            ),
            key="pay_select",
        )
        new_status = st.radio("Payment status", PAYMENT_STATUS_OPTIONS, horizontal=True)
        if st.button("Update payment"):
            run_query("UPDATE orders SET payment_status = ? WHERE id = ?", (new_status, int(pay_id)))
            st.success("Payment status updated.")
            st.rerun()

    if not unpaid.empty:
        st.subheader("Generate a payment reminder")
        reminder_id = st.selectbox(
            "Order to remind about",
            unpaid["id"].tolist(),
            format_func=lambda oid: "#{} - {}".format(
                oid, unpaid.loc[unpaid["id"] == oid, "customer_name"].iloc[0]
            ),
            key="reminder_select",
        )
        reminder_language = st.selectbox("Language", ["English", "Urdu", "Roman Urdu"], key="reminder_lang")

        if st.button("Generate reminder", type="primary"):
            order = unpaid[unpaid["id"] == reminder_id].iloc[0]
            profile = load_profile()
            if pd.notna(order["total"]):
                amount_text = f"Amount due: {order['total']:.0f} {profile['currency'] or 'PKR'}."
            else:
                amount_text = "The amount is not recorded, so do NOT mention any amount."
            system_prompt = (
                "You write short, polite payment reminder messages for a small business. "
                "Never invent bank details, account numbers or amounts. "
                "Return only the message text. " + language_rule(reminder_language)
            )
            user_prompt = (
                f"Business: {profile['business_name'] or 'our business'}\n"
                f"Customer: {order['customer_name']}\n"
                f"Order: {order['quantity']} x {order['product']}\n"
                f"{amount_text}\n"
                f"Payment methods: {profile['payment_methods'] or 'Not provided (do not mention any)'}"
            )
            with st.spinner("Writing reminder..."):
                reminder, error = ask_groq(system_prompt, user_prompt)
            if error:
                st.error(error)
            else:
                st.session_state["draft_reminder"] = reminder

        if "draft_reminder" in st.session_state:
            st.text_area("Reminder (you can edit it)", value=st.session_state["draft_reminder"], height=180)
            st.caption("Copy this message and send it to your customer.")


# ------------------------------------------------------------------
# PAGE: FOLLOW-UPS
# ------------------------------------------------------------------
elif page == "Follow-ups":
    st.title("🔔 Customer Follow-ups")
    st.caption("These customers asked questions but have not placed an order yet.")

    enquiries = load_enquiries()
    open_enquiries = enquiries[enquiries["status"] == "Open"]

    if open_enquiries.empty:
        st.info("No open enquiries. Save enquiries from the Customer Support page to follow up on them here.")
    else:
        st.dataframe(
            open_enquiries[["id", "customer_name", "contact", "message", "created_at"]].rename(columns={
                "id": "Enquiry #", "customer_name": "Customer", "contact": "Contact",
                "message": "Message", "created_at": "Date",
            }),
            use_container_width=True,
            hide_index=True,
        )

        enquiry_id = st.selectbox(
            "Choose enquiry",
            open_enquiries["id"].tolist(),
            format_func=lambda eid: "#{} - {}".format(
                eid, open_enquiries.loc[open_enquiries["id"] == eid, "customer_name"].iloc[0]
            ),
        )
        followup_language = st.selectbox("Language", ["English", "Urdu", "Roman Urdu"], key="followup_lang")

        if st.button("Generate follow-up message", type="primary"):
            enquiry = open_enquiries[open_enquiries["id"] == enquiry_id].iloc[0]
            system_prompt = (
                "You write short, polite and professional follow-up messages for a small business. "
                "The customer asked a question earlier but did not order. Gently ask if they need "
                "any help or would like to place an order. Do NOT offer discounts or invent any "
                "prices, offers or policies. Return only the message text. "
                + language_rule(followup_language)
                + "\n\nBUSINESS INFORMATION:\n" + build_business_info()
            )
            user_prompt = (
                f"Customer name: {enquiry['customer_name']}\n"
                f"Customer's earlier message: {enquiry['message']}\n"
                f"Our earlier reply: {enquiry['reply']}"
            )
            with st.spinner("Writing follow-up..."):
                followup, error = ask_groq(system_prompt, user_prompt)
            if error:
                st.error(error)
            else:
                st.session_state["draft_followup"] = followup

        if "draft_followup" in st.session_state:
            st.text_area("Follow-up (you can edit it)", value=st.session_state["draft_followup"], height=180)
            st.caption("Copy this message and send it to your customer.")

        col_a, col_b = st.columns(2)
        if col_a.button("Mark as converted (customer ordered)"):
            run_query("UPDATE enquiries SET status = 'Converted' WHERE id = ?", (int(enquiry_id),))
            st.session_state.pop("draft_followup", None)
            st.rerun()
        if col_b.button("Close enquiry (no longer needed)"):
            run_query("UPDATE enquiries SET status = 'Closed' WHERE id = ?", (int(enquiry_id),))
            st.session_state.pop("draft_followup", None)
            st.rerun()


# ------------------------------------------------------------------
# PAGE: INSIGHTS
# ------------------------------------------------------------------
elif page == "Insights":
    st.title("📊 AI Business Insights")

    orders = load_orders()
    enquiries = load_enquiries()

    if orders.empty and enquiries.empty:
        st.info("No data yet. Save some orders and enquiries first, then come back for insights.")
    else:
        valid_orders = orders[orders["order_status"] != "Cancelled"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Orders (not cancelled)", len(valid_orders))
        col2.metric("Recorded sales value", f"{valid_orders['total'].sum():,.0f}")
        col3.metric("Paid amount", f"{valid_orders[valid_orders['payment_status'] == 'Paid']['total'].sum():,.0f}")

        if not valid_orders.empty:
            left, right = st.columns(2)
            with left:
                st.subheader("Most requested products")
                product_table = (
                    valid_orders.groupby("product")["quantity"].sum()
                    .sort_values(ascending=False).reset_index()
                )
                product_table.columns = ["Product", "Units ordered"]
                st.dataframe(
                    product_table,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Units ordered": st.column_config.ProgressColumn(
                            "Units ordered", min_value=0,
                            max_value=int(product_table["Units ordered"].max()), format="%d",
                        )
                    },
                )
            with right:
                st.subheader("Orders per day")
                day_table = valid_orders["created_at"].str[:10].value_counts().sort_index().reset_index()
                day_table.columns = ["Date", "Orders"]
                st.dataframe(
                    day_table,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Orders": st.column_config.ProgressColumn(
                            "Orders", min_value=0,
                            max_value=int(day_table["Orders"].max()), format="%d",
                        )
                    },
                )

        st.subheader("AI summary and suggestions")
        if st.button("Generate AI insights", type="primary"):
            if valid_orders.empty:
                product_text = "No orders yet"
            else:
                product_text = valid_orders.groupby("product")["quantity"].sum().sort_values(ascending=False).to_string()
            recent_questions = "\n".join("- " + m for m in enquiries["message"].head(30).tolist()) or "No enquiries yet"

            data_summary = (
                f"Total orders: {len(orders)}\n"
                f"Order status counts: {orders['order_status'].value_counts().to_dict()}\n"
                f"Payment status counts: {orders['payment_status'].value_counts().to_dict()}\n"
                f"Recorded sales value (known totals only): {valid_orders['total'].sum():.0f}\n"
                f"Units ordered per product:\n{product_text}\n"
                f"Enquiry status counts: {enquiries['status'].value_counts().to_dict()}\n"
                f"Recent customer questions:\n{recent_questions}"
            )
            system_prompt = (
                "You are a business analyst for a small business. Use ONLY the data given. "
                "Never invent numbers. If there is too little data, say so honestly.\n"
                "Write a short report with these headings: "
                "1) Frequently requested products, 2) Common customer questions, "
                "3) Order statistics, 4) Sales patterns, 5) Suggestions to improve the business. "
                "Use simple English and short bullet points."
            )
            with st.spinner("Analysing your data..."):
                insights, error = ask_groq(system_prompt, data_summary)
            if error:
                st.error(error)
            else:
                st.session_state["insights"] = insights

        if "insights" in st.session_state:
            st.markdown(st.session_state["insights"])
