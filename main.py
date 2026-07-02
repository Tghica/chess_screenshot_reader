import os
import sys
import cv2
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np
from detector import Detector
from utils import read_image
from fen_generator import fen_generator
from fen_generator.board_renderer import draw_board_on_axes


def main():
    if len(sys.argv) != 2:
        print("Usage: python main.py <image_path>")
        return
    
    img_path = sys.argv[1]
    img = read_image(img_path)
    
    model_path = os.path.join('model', 'screenshotReader_endToEnd_model2.pt')
    detector = Detector(model_path=model_path)

    detections = detector.detect(img)
    annotated_frame = detector.draw_annotations(img.copy(), detections)
    
    FEN_generator = fen_generator.FENGenerator(img)
    squares = FEN_generator.crop_board_into_squares(detections)
    
    fen = FEN_generator.generate_fen(detections, squares)
    print('FEN: \n%s' % fen)

    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(img_path))[0]
    output_path = os.path.join(output_dir, '%s_result.jpg' % base_name)

    # cv2 uses BGR ordering; matplotlib expects RGB.
    annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

    # Side-by-side: original detected image (left) and reconstructed
    # chess.com-style board built from the FEN (right).
    fig, (ax_img, ax_board) = plt.subplots(1, 2, figsize=(16, 8))

    ax_img.imshow(annotated_rgb)
    ax_img.axis('off')
    ax_img.set_title('Detected pieces')

    draw_board_on_axes(ax_board, fen)
    ax_board.set_title('Reconstructed board')

    fig.suptitle('FEN: %s' % fen, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=150, format='jpeg')
    plt.close(fig)

    print('Result image saved to: %s' % output_path)

if __name__ == "__main__":
    main()


