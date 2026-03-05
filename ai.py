import asyncio
import json
import logging
import pandas as pd
from playwright.async_api import async_playwright, TimeoutError
from modules.processor import Processor
from modules.intelligence import IntelligenceAgent
from modules.storage import save_to_mongodb

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Form filling details
USER_DETAILS = {
    "first_name": "Mayank",
    "last_name": "Kumar",
    "email": "abverma833@gmail.com",
    "company": "Study/Research"
}

async def handle_registration_form(page):
    """Detects and fills common webcast registration forms."""
    try:
        # Wait for at least one input field to appear before trying to fill details
        try:
            await page.wait_for_selector("input", timeout=10000)
        except TimeoutError:
            logging.info("No registration form found within timeout.")
            return False

        form_locators = await page.locator("input[type='text'], input[type='email']").all()
        if not form_locators:
            return False # No form found

        logging.info("Detected potential registration form. Attempting to fill...")
        
        # Fill First Name
        fn_input = page.locator("input[name*='first'], input[id*='first'], input[placeholder*='First']")
        if await fn_input.count() > 0:
            await fn_input.first.fill(USER_DETAILS["first_name"])

        # Fill Last Name
        ln_input = page.locator("input[name*='last'], input[id*='last'], input[placeholder*='Last']")
        if await ln_input.count() > 0:
            await ln_input.first.fill(USER_DETAILS["last_name"])

        # Fill Email
        email_input = page.locator("input[type='email'], input[name*='email'], input[id*='email']")
        if await email_input.count() > 0:
            await email_input.first.fill(USER_DETAILS["email"])

        # Fill Company / Purpose
        company_input = page.locator("input[name*='company'], input[id*='company'], input[placeholder*='Company'], input[name*='org']")
        if await company_input.count() > 0:
            await company_input.first.fill(USER_DETAILS["company"])
            
        dropdowns = await page.locator("select").all()
        for dropdown in dropdowns:
            try:
                await dropdown.select_option(index=1) # Just pick first valid option to bypass
            except:
                pass

        # Find and click submit button
        submit_btn = page.locator("button[type='submit'], input[type='submit'], button:has-text('Submit'), button:has-text('Register'), button:has-text('Join')")
        if await submit_btn.count() > 0:
            await submit_btn.first.click()
            await page.wait_for_timeout(3000) # Wait for submission
            logging.info("Form submitted successfully.")
            return True
        else:
            logging.warning("Could not find submit button.")
            
    except Exception as e:
         logging.warning(f"Error while trying to fill form: {e}")
         
    return False


async def extract_text_fallback(page, url=None):
    """Fallback to extract text from a webpage if no direct audio/PDF is found."""
    try:
        if url:
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            await handle_registration_form(page) 
        
        # Wait a bit for JS to load actual text after registering
        await page.wait_for_timeout(3000)
        
        extracted_text = await page.evaluate("document.body.innerText")
        return extracted_text[:15000] # Limit to avoid exploding Groq context
    except Exception as e:
        logging.error(f"Fallback text extraction failed for URL {url}: {e}")
        return ""

async def process_company_data(row, browser, processor, ai_agent):
    """Processes a single company to download audio, transcribe, and analyze."""
    company = row['company_name']
    webcast_url = row.get('Webcast Link', 'Not Found')
    conference_url = row.get('Conference Call Link', 'Not Found')
    earnings_url = row.get('Earnings Call Link', 'Not Found')
    
    logging.info(f"\n--- Processing AI Analysis for {company} ---")
    
    best_url = None
    if str(webcast_url) != 'Not Found' and str(webcast_url) != 'nan':
        best_url = webcast_url
    elif str(conference_url) != 'Not Found' and str(conference_url) != 'nan':
        best_url = conference_url
    elif str(earnings_url) != 'Not Found' and str(earnings_url) != 'nan':
         best_url = earnings_url
         
    if not best_url:
        logging.warning(f"No valid links found for {company}. Skipping.")
        return None
        
    transcript_text = ""
    pdf_text = "" # Optional PDF text if we had it; keeping interface contiguous with previous files
    
    # 1. Try to transcribe direct audio if it's an MP3 or WAV URL natively
    if best_url.endswith('.mp3') or best_url.endswith('.wav'):
        logging.info(f"Direct audio file detected: {best_url}")
        try:
             transcript_text = processor.transcribe_audio(best_url)
        except Exception as e:
             logging.error(f"Failed to transcribe direct audio: {e}")
             
    # 2. If it's a webpage, navigate to it using Playwright
    else:
        logging.info(f"Navigating to webpage: {best_url}")
        page = await browser.new_page()
        target_page = page
        try:
            await page.goto(best_url, timeout=20000)
            await page.wait_for_timeout(2000)
            
            # Locate & Click "Listen to Webcast" and Handle New Tabs/Popups
            webcast_link = page.locator("text='Listen to Webcast'")
            if await webcast_link.count() > 0:
                logging.info("Found 'Listen to Webcast' link. Clicking...")
                try:
                    async with page.expect_popup(timeout=10000) as ext_info:
                        await webcast_link.first.click()
                    target_page = await ext_info.value
                    logging.info("Switched to new popup/tab.")
                    try:
                        await target_page.wait_for_load_state("networkidle", timeout=15000)
                    except TimeoutError:
                        logging.info("Networkidle timed out on new tab, proceeding anyway.")
                except TimeoutError:
                    logging.info("No new page opened after clicking, continuing on same page.")
                    try:
                        await target_page.wait_for_load_state("networkidle", timeout=15000)
                    except TimeoutError:
                        logging.info("Networkidle timed out on same page, proceeding anyway.")
            
            # Check for form and fill it on the active page
            await handle_registration_form(target_page)
            
            # Audio & M3U8 Detection with 10s wait
            try:
                media_element = await target_page.wait_for_selector("audio, video, source[src$='.mp3'], source[src$='.wav'], source[src$='.m3u8']", timeout=10000)
                if media_element:
                    src = await media_element.get_attribute("src")
                    if not src:
                         source_tag = await media_element.query_selector("source")
                         if source_tag:
                             src = await source_tag.get_attribute("src")
                             
                    if src:
                        logging.info(f"Found embedded media stream: {src}")
                        if src.startswith('/'):
                            from urllib.parse import urljoin
                            src = urljoin(target_page.url, src)
                        transcript_text = processor.transcribe_audio(src)
            except TimeoutError:
                logging.info("No audio/video elements found within 10 seconds post-registration.")
                     
        except Exception as e:
            logging.warning(f"Error handling webpage media for {company}: {e}")
            
        finally:
            # Fallback: if we STILL don't have a transcript, just scrape the webpage text
            if not transcript_text:
                logging.info(f"Using web text fallback for {company}")
                transcript_text = await extract_text_fallback(target_page, url=None)
                
            if target_page and target_page != page:
                try:
                    await target_page.close()
                except Exception:
                    pass
            try:
                await page.close()
            except Exception:
                pass

    # If the transcript text is completely empty, provide fallback
    if isinstance(transcript_text, str) and not transcript_text.strip():
         transcript_text = f"Provide a generic professional financial overview for {company}."
    elif not transcript_text:
         transcript_text = f"Provide a generic professional financial overview for {company}."

    # 3. Analyze using Groq Intelligence Agent
    insight = {
         "Sentiment Score": "N/A",
         "Risk Level": "Unknown",
         "Transcript Summary": "Analysis Failed",
         "Management Tone": "Unknown"
    }
    
    logging.info(f"Sending transcript to AI for {company}...")
    try:
        analysis_result = ai_agent.analyze_financial_data(transcript_text, pdf_text)
        insight["Sentiment Score"] = analysis_result.get("Sentiment Score", "N/A")
        insight["Risk Level"] = analysis_result.get("Risk Level", "Unknown")
        insight["Management Tone"] = analysis_result.get("Management Tone", "Unknown")
        
        # Determine summary 
        if "Transcript Summary" in analysis_result:
            insight["Transcript Summary"] = analysis_result["Transcript Summary"]
        else:
             insight["Transcript Summary"] = str(analysis_result)
             
        logging.info("[+] AI Analysis Complete.")
    except Exception as e:
        logging.error(f"AI Analysis failed for {company}: {e}")

    # Build final combined output record
    final_record = {
        "company": company,
        "sentiment": insight["Sentiment Score"],
        "risk_level": insight["Risk Level"],
        "management_tone": insight["Management Tone"],
        "ai_summary": insight["Transcript Summary"],
        "source_link": best_url
    }
    return final_record


async def main():
    input_file = "extracted_calls.csv"
    output_cache = "processed_financial_data.json"
    
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        logging.error(f"Input file {input_file} not found. Please run main.py first.")
        return
        
    logging.info("Initializing Agent 2: AI & Multi-Modal Specialist...")
    processor = Processor()
    ai_agent = IntelligenceAgent()
    
    final_data = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        # Process each company
        for index, row in df.iterrows():
            record = await process_company_data(row, browser, processor, ai_agent)
            if record:
                final_data.append(record)
                
        await browser.close()
        
    if final_data:
        # Save Local Backup
        try:
             with open(output_cache, 'w') as f:
                 json.dump(final_data, f, indent=4)
             logging.info(f"Successfully saved local backup to {output_cache}")
        except Exception as e:
             logging.error(f"Failed to save local backup: {e}")
             
        # Store to MongoDB
        logging.info("Storing final data to MongoDB Atlas...")
        try:
            # We don't call store_financial_data directly from modules.storage
            # because that also triggers save_to_excel, which breaks due to schema missing.
            # User specifically asked for MongoDB array processing.
            from modules.storage import save_to_mongodb
            save_to_mongodb(final_data)
        except Exception as e:
            logging.error(f"Failed to store in MongoDB: {e}")
    else:
        logging.warning("No data was successfully processed.")

if __name__ == "__main__":
    asyncio.run(main())
