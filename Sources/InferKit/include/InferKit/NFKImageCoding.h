//
//  NFKImageCoding.h
//  InferKit
//

#ifndef NFKImageCoding_h
#define NFKImageCoding_h

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKImageCoding
	@abstract   Encoded image bytes to and from the image representations the contract carries.
	@discussion A remote service takes an image as PNG bytes and returns one the same way, while
				a request carries a CGImage, a CVPixelBuffer, or an MTLTexture under NFKInputImage
				and a backend answers with a CVPixelBuffer under NFKOutputImage. This is the
				conversion between the two, over ImageIO. The three representations are accepted
				wherever an image is taken. A texture must be BGRA8 or RGBA8. A pixel buffer is
				32BGRA or 32RGBA, or one of the 8-bit biplanar 4:2:0 formats a camera and a video
				decoder produce (420v and 420f), which VideoToolbox converts by the buffer's own
				color attachments. Anything else answers nil rather than a wrong picture. Decoding
				accepts any format ImageIO reads.

				Orientation:
				- Encoded bytes decode upright. A file that stores its pixels turned and names the
				  turn in its orientation tag (a portrait photograph from a phone) comes back with
				  the pixels moved, which is what PIL's `exif_transpose` does for the reference
				  pipelines.
				- A CGImage, pixel buffer, or texture carries no orientation and is read as it is.

				Alpha:
				- A texture holds straight (unpremultiplied) color, so its PNG keeps every byte,
				  including the color under zero alpha.
				- A pixel buffer holds premultiplied color, the form CoreVideo and Core Image use
				  and the form pixelBufferWithCGImage: draws.
				Introduced in InferKit 0.3.0.
*/
@interface NFKImageCoding : NSObject

- (instancetype)init NS_UNAVAILABLE;

/*! PNG bytes for a CGImage, CVPixelBuffer, or MTLTexture, or nil where the representation is not one of those. */
+ (nullable NSData *)PNGDataForImage:(id)image;

/*! A data URL ("data:image/png;base64,…") for an image, which is how a chat endpoint takes one inline. */
+ (nullable NSString *)dataURLForImage:(id)image;

/*! A CGImage for a CGImage, CVPixelBuffer, or MTLTexture. The caller releases it. */
+ (nullable CGImageRef)CGImageForImage:(id)image CF_RETURNS_RETAINED;

/*! An upright CGImage decoded from PNG, JPEG, or any other format ImageIO reads, with the file's
	orientation tag applied to the pixels. An image stored upright keeps ImageIO's own layout and
	color space; a turned one keeps its samples and has them moved. The caller releases it.
	Introduced in InferKit 0.4.0. */
+ (nullable CGImageRef)CGImageWithImageData:(NSData *)data CF_RETURNS_RETAINED;

/*! A 32BGRA pixel buffer decoded from PNG, JPEG, or any other format ImageIO reads, upright. The
	caller releases it. */
+ (nullable CVPixelBufferRef)pixelBufferWithImageData:(NSData *)data CF_RETURNS_RETAINED;

/*! A 32BGRA pixel buffer drawn from a CGImage. The caller releases it. */
+ (nullable CVPixelBufferRef)pixelBufferWithCGImage:(CGImageRef)image CF_RETURNS_RETAINED;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKImageCoding_h */
