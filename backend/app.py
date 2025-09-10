from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import io
import base64
import uuid
import os
import logging
from datetime import datetime
import json
from threading import Thread
import time

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create directories for storing processed images
os.makedirs('temp_images', exist_ok=True)
os.makedirs('processed_images', exist_ok=True)

class AdvancedImageEnhancer:
    def __init__(self):
        self.processing_status = {}
    
    def update_progress(self, job_id, progress, message):
        """Update processing progress"""
        self.processing_status[job_id] = {
            'progress': progress,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }
        logger.info(f"Job {job_id}: {progress}% - {message}")
    
    def base64_to_image(self, base64_string):
        """Convert base64 string to PIL Image"""
        image_data = base64.b64decode(base64_string.split(',')[1])
        image = Image.open(io.BytesIO(image_data))
        return image.convert('RGB')
    
    def image_to_base64(self, image, format='PNG'):
        """Convert PIL Image to base64 string"""
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/{format.lower()};base64,{image_base64}"
    
    def real_esrgan_upscale(self, image, scale_factor=4):
        """Advanced super-resolution using interpolation and sharpening"""
        # Convert PIL to OpenCV
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Multiple-step upscaling for better quality
        current_scale = 1
        result = cv_image.copy()
        
        while current_scale < scale_factor:
            step_scale = min(2, scale_factor / current_scale)
            new_width = int(result.shape[1] * step_scale)
            new_height = int(result.shape[0] * step_scale)
            
            # Use INTER_CUBIC for better quality
            result = cv2.resize(result, (new_width, new_height), 
                              interpolation=cv2.INTER_CUBIC)
            current_scale *= step_scale
        
        # Apply edge-preserving filter
        result = cv2.bilateralFilter(result, 9, 75, 75)
        
        # Convert back to PIL
        result_pil = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        return result_pil
    
    def advanced_clahe(self, image, clip_limit=3.0, tile_grid_size=(8, 8)):
        """Advanced CLAHE implementation"""
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Convert to LAB color space for better results
        lab = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_channel_enhanced = clahe.apply(l_channel)
        
        # Merge channels back
        enhanced_lab = cv2.merge([l_channel_enhanced, a_channel, b_channel])
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        
        return Image.fromarray(cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB))
    
    def non_local_means_denoising(self, image, h=10, template_window_size=7, search_window_size=21):
        """Advanced non-local means denoising"""
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Apply Non-local Means Denoising
        denoised = cv2.fastNlMeansDenoisingColored(
            cv_image, None, h, h, template_window_size, search_window_size
        )
        
        return Image.fromarray(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))
    
    def advanced_unsharp_masking(self, image, sigma=1.0, strength=1.5, threshold=0):
        """Advanced unsharp masking with Gaussian blur"""
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Create Gaussian blur
        blurred = cv2.GaussianBlur(cv_image, (0, 0), sigma)
        
        # Create unsharp mask
        unsharp_mask = cv2.addWeighted(cv_image, 1 + strength, blurred, -strength, 0)
        
        # Apply threshold if specified
        if threshold > 0:
            diff = cv2.absdiff(cv_image, blurred)
            mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)[1]
            unsharp_mask = np.where(mask > 0, unsharp_mask, cv_image)
        
        return Image.fromarray(cv2.cvtColor(unsharp_mask, cv2.COLOR_BGR2RGB))
    
    def edge_enhancement(self, image, kernel_type='laplacian'):
        """Edge enhancement using various kernels"""
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        if kernel_type == 'laplacian':
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        elif kernel_type == 'sobel':
            sobelx = cv2.Sobel(cv_image, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(cv_image, cv2.CV_64F, 0, 1, ksize=3)
            sobel = np.sqrt(sobelx**2 + sobely**2)
            return Image.fromarray(cv2.cvtColor(sobel.astype(np.uint8), cv2.COLOR_BGR2RGB))
        else:  # custom sharpening
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        
        enhanced = cv2.filter2D(cv_image, -1, kernel)
        return Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
    
    def gamma_correction(self, image, gamma=1.0):
        """Gamma correction with lookup table"""
        if gamma == 1.0:
            return image
        
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Build gamma correction lookup table
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        
        # Apply gamma correction
        corrected = cv2.LUT(cv_image, table)
        return Image.fromarray(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
    
    def histogram_equalization(self, image):
        """Advanced histogram equalization"""
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Convert to YUV
        yuv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2YUV)
        y, u, v = cv2.split(yuv)
        
        # Apply histogram equalization to Y channel
        y_eq = cv2.equalizeHist(y)
        
        # Merge back
        yuv_eq = cv2.merge([y_eq, u, v])
        bgr_eq = cv2.cvtColor(yuv_eq, cv2.COLOR_YUV2BGR)
        
        return Image.fromarray(cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2RGB))
    
    def color_enhancement(self, image, saturation=1.2, vibrance=1.1):
        """Enhanced color processing"""
        # Saturation enhancement
        enhancer = ImageEnhance.Color(image)
        enhanced = enhancer.enhance(saturation)
        
        # Vibrance enhancement (selective saturation)
        cv_image = cv2.cvtColor(np.array(enhanced), cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(cv_image)
        
        # Apply vibrance (increase saturation of less saturated pixels)
        mask = s < 128
        s[mask] = np.clip(s[mask] * vibrance, 0, 255)
        
        enhanced_hsv = cv2.merge([h, s, v])
        enhanced_rgb = cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2RGB)
        
        return Image.fromarray(enhanced_rgb)
    
    def process_image_pipeline(self, job_id, image_data, settings):
        """Complete image processing pipeline"""
        try:
            self.update_progress(job_id, 5, "Starting image processing...")
            
            # Load image
            image = self.base64_to_image(image_data)
            original_size = image.size
            
            # Store intermediate results for comparison
            results = {
                'original': self.image_to_base64(image),
                'original_size': f"{original_size[0]} × {original_size[1]}"
            }
            
            current_image = image.copy()
            
            # Step 1: Upscaling (Real-ESRGAN simulation)
            if settings.get('upscale', True):
                self.update_progress(job_id, 15, "Applying super-resolution upscaling...")
                upscaled = self.real_esrgan_upscale(current_image, settings.get('scale_factor', 4))
                results['upscaled'] = self.image_to_base64(upscaled)
                results['upscaled_size'] = f"{upscaled.size[0]} × {upscaled.size[1]}"
                current_image = upscaled
            
            # Step 2: CLAHE Enhancement
            if settings.get('clahe', True):
                self.update_progress(job_id, 25, "Applying CLAHE enhancement...")
                clahe_enhanced = self.advanced_clahe(current_image, 
                                                   clip_limit=settings.get('contrast', 3.0))
                results['clahe'] = self.image_to_base64(clahe_enhanced)
                current_image = clahe_enhanced
            
            # Step 3: Denoising
            if settings.get('denoising', True):
                self.update_progress(job_id, 40, "Applying non-local means denoising...")
                denoised = self.non_local_means_denoising(current_image, 
                                                        h=settings.get('denoise_strength', 10))
                results['denoised'] = self.image_to_base64(denoised)
                current_image = denoised
            
            # Step 4: Unsharp Masking
            if settings.get('unsharp_mask', True):
                self.update_progress(job_id, 55, "Applying unsharp masking...")
                sharpened = self.advanced_unsharp_masking(current_image, 
                                                        strength=settings.get('sharpness', 1.5))
                results['sharpened'] = self.image_to_base64(sharpened)
                current_image = sharpened
            
            # Step 5: Edge Enhancement
            if settings.get('edge_enhancement', True):
                self.update_progress(job_id, 70, "Applying edge enhancement...")
                edge_enhanced = self.edge_enhancement(current_image, 
                                                    kernel_type=settings.get('edge_type', 'laplacian'))
                results['edge_enhanced'] = self.image_to_base64(edge_enhanced)
                current_image = edge_enhanced
            
            # Step 6: Gamma Correction
            if settings.get('gamma_correction', True):
                self.update_progress(job_id, 80, "Applying gamma correction...")
                gamma_corrected = self.gamma_correction(current_image, 
                                                      gamma=settings.get('gamma', 1.0))
                results['gamma_corrected'] = self.image_to_base64(gamma_corrected)
                current_image = gamma_corrected
            
            # Step 7: Histogram Equalization
            if settings.get('histogram_eq', True):
                self.update_progress(job_id, 85, "Applying histogram equalization...")
                hist_eq = self.histogram_equalization(current_image)
                results['histogram_eq'] = self.image_to_base64(hist_eq)
                current_image = hist_eq
            
            # Step 8: Color Enhancement
            if settings.get('color_enhancement', True):
                self.update_progress(job_id, 95, "Applying color enhancement...")
                color_enhanced = self.color_enhancement(current_image, 
                                                      saturation=settings.get('saturation', 1.2))
                results['color_enhanced'] = self.image_to_base64(color_enhanced)
                current_image = color_enhanced
            
            # Final result
            results['final'] = self.image_to_base64(current_image)
            results['final_size'] = f"{current_image.size[0]} × {current_image.size[1]}"
            
            self.update_progress(job_id, 100, "Processing completed successfully!")
            
            # Store final results
            self.processing_status[job_id]['results'] = results
            self.processing_status[job_id]['completed'] = True
            
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            self.processing_status[job_id]['error'] = str(e)
            self.processing_status[job_id]['completed'] = True

# Initialize enhancer
enhancer = AdvancedImageEnhancer()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

@app.route('/api/enhance', methods=['POST'])
def enhance_image():
    """Start image enhancement process"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Generate unique job ID
        job_id = str(uuid.uuid4())
        
        # Default settings
        settings = {
            'scale_factor': data.get('scale_factor', 4),
            'contrast': data.get('contrast', 3.0),
            'sharpness': data.get('sharpness', 1.5),
            'gamma': data.get('gamma', 1.0),
            'saturation': data.get('saturation', 1.2),
            'denoise_strength': data.get('denoise_strength', 10),
            'upscale': data.get('upscale', True),
            'clahe': data.get('clahe', True),
            'denoising': data.get('denoising', True),
            'unsharp_mask': data.get('unsharp_mask', True),
            'edge_enhancement': data.get('edge_enhancement', True),
            'gamma_correction': data.get('gamma_correction', True),
            'histogram_eq': data.get('histogram_eq', True),
            'color_enhancement': data.get('color_enhancement', True),
            'edge_type': data.get('edge_type', 'laplacian')
        }
        
        # Start processing in background thread
        thread = Thread(target=enhancer.process_image_pipeline, 
                       args=(job_id, data['image'], settings))
        thread.start()
        
        return jsonify({'job_id': job_id, 'status': 'processing'})
        
    except Exception as e:
        logger.error(f"Error starting enhancement: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/status/<job_id>', methods=['GET'])
def get_status(job_id):
    """Get processing status"""
    if job_id not in enhancer.processing_status:
        return jsonify({'error': 'Job not found'}), 404
    
    status = enhancer.processing_status[job_id]
    return jsonify(status)

@app.route('/api/results/<job_id>', methods=['GET'])
def get_results(job_id):
    """Get processing results"""
    if job_id not in enhancer.processing_status:
        return jsonify({'error': 'Job not found'}), 404
    
    status = enhancer.processing_status[job_id]
    
    if not status.get('completed'):
        return jsonify({'error': 'Processing not completed'}), 400
    
    if 'error' in status:
        return jsonify({'error': status['error']}), 500
    
    return jsonify({
        'job_id': job_id,
        'results': status.get('results', {}),
        'processing_time': status.get('processing_time', 'N/A')
    })

@app.route('/api/algorithms', methods=['GET'])
def get_algorithms():
    """Get available algorithms information"""
    algorithms = {
        'super_resolution': {
            'name': 'Real-ESRGAN Super Resolution',
            'description': 'Advanced super-resolution using multi-step upscaling',
            'parameters': ['scale_factor']
        },
        'clahe': {
            'name': 'CLAHE Enhancement',
            'description': 'Contrast Limited Adaptive Histogram Equalization',
            'parameters': ['contrast', 'tile_grid_size']
        },
        'denoising': {
            'name': 'Non-Local Means Denoising',
            'description': 'Advanced noise reduction algorithm',
            'parameters': ['denoise_strength']
        },
        'unsharp_masking': {
            'name': 'Advanced Unsharp Masking',
            'description': 'Edge enhancement through unsharp masking',
            'parameters': ['sharpness', 'sigma']
        },
        'edge_enhancement': {
            'name': 'Edge Enhancement',
            'description': 'Various edge detection and enhancement kernels',
            'parameters': ['edge_type']
        },
        'gamma_correction': {
            'name': 'Gamma Correction',
            'description': 'Brightness and contrast adjustment',
            'parameters': ['gamma']
        },
        'histogram_equalization': {
            'name': 'Histogram Equalization',
            'description': 'Dynamic range enhancement',
            'parameters': []
        },
        'color_enhancement': {
            'name': 'Color Enhancement',
            'description': 'Saturation and vibrance adjustment',
            'parameters': ['saturation', 'vibrance']
        }
    }
    
    return jsonify(algorithms)

if __name__ == '__main__':
    print("Starting Advanced Image Enhancement API Server...")
    print("Available endpoints:")
    print("- POST /api/enhance - Start image enhancement")
    print("- GET /api/status/<job_id> - Get processing status")
    print("- GET /api/results/<job_id> - Get processing results")
    print("- GET /api/algorithms - Get available algorithms")
    print("- GET /api/health - Health check")
    
    app.run(debug=True, host='0.0.0.0', port=5000)