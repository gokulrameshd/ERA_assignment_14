import os
from pypdf import PdfReader, PdfWriter, errors

def convert_pdf_to_txt(pdf_path: str, output_dir: str = None) -> bool:
    """
    Converts a PDF file to a plain text (.txt) file.

    :param pdf_path: The full path to the input PDF file.
    :param output_dir: Optional directory where the .txt file will be saved.
                       If None, the .txt file is saved in the same directory as the PDF.
    :return: True if conversion was successful, False otherwise.
    """
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at path: {pdf_path}")
        return False

    try:
        # 1. Create a PdfReader object
        reader = PdfReader(pdf_path)

        # 2. Extract text from all pages
        text_content = ""
        for page in reader.pages:
            # Extract text from the current page
            text_content += page.extract_text() + "\n\n" # Add line breaks for separation

        # 3. Determine output path
        base_name = os.path.basename(pdf_path)
        file_name_without_ext = os.path.splitext(base_name)[0]
        
        if output_dir:
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            output_txt_path = os.path.join(output_dir, f"{file_name_without_ext}.txt")
        else:
            pdf_dir = os.path.dirname(pdf_path)
            output_txt_path = os.path.join(pdf_dir, f"{file_name_without_ext}.txt")

        # 4. Write the extracted text to a .txt file
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write(text_content)
        
        print(f"✅ Success: Converted '{base_name}' to '{output_txt_path}'")
        return True

    except errors.PdfReadError:
        print(f"⚠️ Error: Failed to read PDF file. It might be encrypted or corrupted: {pdf_path}")
        return False
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        return False

# --- Example Usage ---
if __name__ == "__main__":
    # ⚠️ 1. CHANGE THIS to the actual path of your PDF file
    input_pdf_file = "/mnt/fb0d7ad2-8ef1-4b6e-b1d2-0c53fa7701b7/TSAI/ERA/session_14/assignment/data/Fox&Haeberle_Final_Web.pdf" 
    
    # 2. OPTIONAL: Specify an output directory (e.g., a folder named 'output_files')
    # If set to None, the .txt file saves next to the PDF.
    output_folder = "/mnt/fb0d7ad2-8ef1-4b6e-b1d2-0c53fa7701b7/TSAI/ERA/session_14/assignment/data"

    # Example 1: Successful conversion (assuming 'sample_document.pdf' exists)
    convert_pdf_to_txt(input_pdf_file, output_folder)

    # Example 2: Handling a non-existent file
    # convert_pdf_to_txt("non_existent_file.pdf")
    
    # Example 3: Specifying an output directory
    # convert_pdf_to_txt(input_pdf_file, output_dir="converted_texts")